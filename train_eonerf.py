import argparse
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from radiance_fields.eonerf import EONerfMLP
from utils import set_random_seed, load_ims_to_tensorboard, get_learning_rate, visualize_depth

from nerfacc import OccGridEstimator

from torch.utils.tensorboard import SummaryWriter
import metrics
import datetime
import os
import sys
import re

from opt import get_opts
from datasets.satellite import load_dataset_from_args, count_training_images, save_outputs_to_images
from datasets.satellite import save_depth_priors_img, define_satrays_from_tensors
from sat_rendering import render_image, render_image_old
from sat_utils import compute_mae_and_save_dsm_diff

from torch.utils.data import DataLoader
#from osgeo import gdal

os.environ["CUDA_LAUNCH_BLOCKING"] = "0, 1"


def parse_local_resume_args():
    """Parse resume-only flags before opt.get_opts(), so opt.py does not need to change."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint in logs_dir/exp_name/ckpts.",
    )
    parser.add_argument(
        "--resume_ckpt",
        type=str,
        default=None,
        help="Resume training from a specific checkpoint path.",
    )
    resume_args, remaining_argv = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining_argv
    return resume_args


def find_latest_checkpoint(ckpt_dir):
    ckpt_dir = pathlib.Path(ckpt_dir)
    if not ckpt_dir.exists():
        return None

    ckpts = list(ckpt_dir.glob("*.ckpt")) + list(ckpt_dir.glob("*.pth")) + list(ckpt_dir.glob("*.pt"))
    if len(ckpts) == 0:
        return None

    # Prefer the most recently modified checkpoint.
    return max(ckpts, key=lambda path: path.stat().st_mtime)


def infer_epoch_from_filename(ckpt_path):
    """Fallback for old checkpoints that only saved the epoch in the filename."""
    match = re.search(r"epoch=(\d+)", str(ckpt_path))
    if match is None:
        return None
    return int(match.group(1))


def estimate_step_from_epoch(epoch, train_loader):
    """Approximate global step for old checkpoints that do not contain 'step'."""
    if epoch is None:
        return 0
    return int(epoch) * len(train_loader)


def load_training_checkpoint(
    ckpt_path,
    device,
    radiance_field,
    occupancy_grid,
    optimizer,
    train_loader,
    scheduler=None,
    grad_scaler=None,
):
    ckpt_path = pathlib.Path(ckpt_path)
    print(f"[resume] Loading checkpoint: {ckpt_path}", flush=True)

    checkpoint = torch.load(str(ckpt_path), map_location=device)

    radiance_field.load_state_dict(checkpoint["model_state_dict"])

    if "occ_grid_state_dict" in checkpoint and occupancy_grid is not None:
        occupancy_grid.load_state_dict(checkpoint["occ_grid_state_dict"])
        print("[resume] Loaded occupancy grid state.", flush=True)
    else:
        print("[resume] Warning: checkpoint has no occ_grid_state_dict.", flush=True)

    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print("[resume] Loaded optimizer state.", flush=True)
    else:
        print("[resume] Warning: checkpoint has no optimizer_state_dict.", flush=True)

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print("[resume] Loaded scheduler state.", flush=True)
    else:
        print("[resume] Scheduler state not found; using a fresh scheduler.", flush=True)

    if grad_scaler is not None and "grad_scaler_state_dict" in checkpoint:
        grad_scaler.load_state_dict(checkpoint["grad_scaler_state_dict"])
        print("[resume] Loaded GradScaler state.", flush=True)
    else:
        print("[resume] GradScaler state not found; using a fresh scaler.", flush=True)

    ckpt_epoch = int(checkpoint.get("epoch", infer_epoch_from_filename(ckpt_path) or 0))

    if "step" in checkpoint:
        # New checkpoints: exact global step.
        start_step = int(checkpoint["step"]) + 1
        start_epoch = ckpt_epoch
        print(f"[resume] Found exact step in checkpoint: {checkpoint['step']}", flush=True)
    else:
        # Old checkpoints: no global step was saved, so estimate from epoch.
        start_step = estimate_step_from_epoch(ckpt_epoch, train_loader)
        start_epoch = ckpt_epoch
        print(
            "[resume] Warning: checkpoint does not contain 'step'. "
            f"Estimated step={start_step} from epoch={ckpt_epoch} and len(train_loader)={len(train_loader)}.",
            flush=True,
        )

    loaded_w_depth = checkpoint.get("w_depth", None)
    if loaded_w_depth is not None:
        loaded_w_depth = float(loaded_w_depth)
        print(f"[resume] Loaded w_depth={loaded_w_depth}", flush=True)
    else:
        print("[resume] w_depth not found; using default/recomputed value.", flush=True)

    print(f"[resume] Resume ready: start_epoch={start_epoch}, start_step={start_step}", flush=True)
    return start_epoch, start_step, loaded_w_depth


if __name__ == "__main__":

    torch.cuda.empty_cache()
    set_random_seed(42)

    resume_args = parse_local_resume_args()
    args = get_opts()
    device = f"cuda:{args.gpu_id}"

    render_n_samples = args.n_samples #1024 (default)

    # set the scene bounding box.
    # roi_aabb is a shape (6,) tensor in the format of {minx, miny, minz, maxx, maxy, maxz}
    roi_aabb = [-1., -1., -1., 1., 1., 1.]
    scene_aabb = torch.tensor(roi_aabb, dtype=torch.float32, device=device)
    near_plane = None
    far_plane = None
    render_step_size = (
        (scene_aabb[3:] - scene_aabb[:3]).max()
        / render_n_samples
    ).item()
    grid_resolution = args.n_grid

    # set the radiance field we want to train.
    requested_train_steps = int(args.max_train_steps)
    grad_scaler = torch.cuda.amp.GradScaler(1)
    n_input_images = count_training_images(args.root_dir)
    radiance_field = EONerfMLP(n_input_images,
                               radiometric_normalization=args.radiometric_normalization).to(device)

    optimizer = torch.optim.Adam(radiance_field.parameters(), lr=float(args.lr))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)

    # set the dataset
    train_dataset = load_dataset_from_args(args, split="train")
    val_dataset = load_dataset_from_args(args, split="val")
    train_loader = DataLoader(train_dataset, shuffle=True, num_workers=1, batch_size=args.batch_size, pin_memory=False)
    val_loader = DataLoader(val_dataset, shuffle=True, num_workers=1, batch_size=args.batch_size, pin_memory=False)
    print("datasets successfully loaded", flush=True)

    occupancy_grid = OccGridEstimator(roi_aabb=roi_aabb, resolution=grid_resolution, levels=1).to(device)
    print("occupancy grid is ready", flush=True)
    #occupancy_grid = None

    # training
    log_dir = os.path.join(args.logs_dir, args.exp_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    print("tensorboard log is ready", flush=True)

    # do we have prior info available ?
    depth_prior_available = train_dataset.prior_depths is not None
    if depth_prior_available:
        print(f"Using depth priors from {args.init_dsm_path} !", flush=True)
    conf_prior_available = train_dataset.prior_confs is not None
    if conf_prior_available:
        print(f"Using confidence priors from {args.init_conf_path} !", flush=True)
    shadow_prior_available = train_dataset.prior_shadows is not None
    if shadow_prior_available:
        print(f"Using shadow priors from {args.shadow_masks_dir} !", flush=True)

    w_depth = 100.0
    start_epoch = 0
    step = 0
    is_resuming = bool(resume_args.resume or resume_args.resume_ckpt is not None)

    if is_resuming:
        ckpt_path = resume_args.resume_ckpt
        if ckpt_path is None:
            ckpt_path = find_latest_checkpoint(os.path.join(log_dir, "ckpts"))

        if ckpt_path is None:
            raise FileNotFoundError(
                f"No checkpoint found in {os.path.join(log_dir, 'ckpts')}. "
                "Run without --resume to start from scratch."
            )

        start_epoch, step, loaded_w_depth = load_training_checkpoint(
            ckpt_path=ckpt_path,
            device=device,
            radiance_field=radiance_field,
            occupancy_grid=occupancy_grid,
            optimizer=optimizer,
            train_loader=train_loader,
            scheduler=scheduler,
            grad_scaler=grad_scaler,
        )
        if loaded_w_depth is not None:
            w_depth = loaded_w_depth

        # IMPORTANT:
        # In resume mode, --max_train_steps means "train this many MORE steps",
        # not "stop at this absolute global step".
        max_steps = step + requested_train_steps
        print(
            f"[resume] Requested additional steps={requested_train_steps}. "
            f"Current step={step}. Training will stop at global step={max_steps}.",
            flush=True,
        )
    else:
        # In fresh training, --max_train_steps remains the absolute stop step.
        max_steps = requested_train_steps
        print(f"[train] Fresh training. Training will stop at step={max_steps}.", flush=True)

    tic = time.time()
    for epoch in range(start_epoch, 10000000):
        for i, data in enumerate(train_loader):

            radiance_field.train()

            # get individual rays
            rays = data["rays"].to(device)
            ts = data["ts"].to(device)
            pixels = data["rgbs"].to(device)
            ray_indices = data["idx"]

            satrays = define_satrays_from_tensors(rays, ts)

            # update occupancy grid
            occupancy_grid.update_every_n_steps(
                step=step,
                occ_eval_fn=lambda x: radiance_field.query_opacity(
                    x, render_step_size
                ),
                n=50,
                occ_thre=1e-2,
            )

            # render
            results, n_rendering_samples = render_image(
                radiance_field,
                occupancy_grid,
                satrays,
                scene_aabb,
                args,
                # rendering options
                epoch_idx=epoch,
                chunk=args.chunk,
                near_plane=near_plane,
                far_plane=far_plane,
                render_step_size=render_step_size,
            )
            if n_rendering_samples == 0:
                step += 1
                if step >= max_steps:
                    print("training stops", flush=True)
                    writer.close()
                    exit()
                continue

            # compute loss
            if epoch < 2:
                loss = F.mse_loss(results["rgb"], pixels)
                loss_dict = {"loss": loss, "coarse_color": loss}
            else:
                loss, loss_dict = metrics.uncertainty_aware_loss(pixels, results["rgb"], results["beta"])

            if depth_prior_available:
                depth_prior = train_dataset.prior_depths[ray_indices].to(device)
                conf_prior = train_dataset.prior_confs[ray_indices].to(device) if conf_prior_available else None
                aux_loss, aux_dict = metrics.depth_loss_L2(depth_prior, results["depth"].squeeze(), conf_prior, w_depth)
                loss, loss_dict = metrics.update_loss_with_aux_term(loss, loss_dict, aux_loss, aux_dict, epoch)

            if shadow_prior_available:
                shadow_prior = train_dataset.prior_shadows[ray_indices].to(device)
                aux_loss, aux_dict = metrics.shadow_loss_L2(shadow_prior, results["geo_shadows"].squeeze(), epoch=epoch)
                aux_dict["shadows_term1"] = aux_loss
                loss, loss_dict = metrics.update_loss_with_aux_term(loss, loss_dict, aux_loss, aux_dict, epoch, start_epoch=2)

            optimizer.zero_grad()
            # do not unscale it because we are using Adam.
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()

            with torch.no_grad():
                psnr_ = metrics.psnr(results["rgb"], pixels)

            # log metrics to tensorboard
            for k in loss_dict.keys():
                writer.add_scalar(f'train/{k}', loss_dict[k], step)
            writer.add_scalar('lr', get_learning_rate(optimizer), step)
            writer.add_scalar('epoch', epoch, step)
            writer.add_scalar('train/psnr', psnr_, step)

            if step % 1000 == 0:
                elapsed_time = time.time() - tic
                print(
                    f"epoch={epoch} | elapsed_time={elapsed_time:.2f}s | step={step} | loss={loss:.5f} | "
                    f"n_rendering_samples={n_rendering_samples:d} | num_rays={len(pixels):d} | psnr={psnr_:.2f}",
                    flush=True,
                )

            val_freq = max((len(train_dataset)//args.batch_size)//1, 1)
            save_freq = max(val_freq*4, 1)

            if step > 0 and step % save_freq == 0:
                ckpt_path = os.path.join(log_dir, f"ckpts/epoch={epoch}_step={step}.ckpt")
                os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                torch.save({
                    'epoch': epoch,
                    'step': step,
                    'max_steps': max_steps,
                    'requested_train_steps': requested_train_steps,
                    'w_depth': w_depth,
                    'occ_grid_state_dict': occupancy_grid.state_dict(),
                    'model_state_dict': radiance_field.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'grad_scaler_state_dict': grad_scaler.state_dict(),
                    'loss': loss.detach().cpu(),
                    'args': vars(args),
                }, ckpt_path)
                print(f"[ckpt] Saved checkpoint: {ckpt_path}", flush=True)

            #val_freq = 20
            if step > 0 and step % val_freq == 0:

                # evaluation
                radiance_field.eval()

                d_metrics = {"loss": [], "coarse_color": [], "coarse_logbeta": [], "psnr": [], "mae": []}
                n_ims_to_eval = min(5, len(val_dataset))
                with torch.no_grad():
                    for i in tqdm.tqdm(range(n_ims_to_eval)):

                        data = val_dataset[i]

                        rays = data["rays"].to(device)
                        ts = torch.zeros_like(rays[:, 0:1]).long().to(device)
                        pixels = data["rgbs"].to(device)
                        satrays = define_satrays_from_tensors(rays, ts)

                        # rendering
                        # test options
                        #test_chunk_size = 512,  # min(args.batch_size, args.chunk),
                        results, n_rendering_samples = render_image(
                            radiance_field,
                            occupancy_grid,
                            satrays,
                            scene_aabb,
                            args,
                            # rendering options
                            epoch_idx=epoch,
                            chunk=args.chunk,
                            near_plane=near_plane,
                            far_plane=far_plane,
                            render_step_size=render_step_size,
                        )

                        # compute metrics
                        loss, loss_dict = metrics.uncertainty_aware_loss(pixels, results["rgb"], results["beta"])
                        psnr_ = metrics.psnr(results["rgb"], pixels)

                        # log to tensorboard
                        h, w = data["h"], data["w"]
                        depth_ = results["depth"].view(h, w, 1)
                        tb_ims = [pixels.view(h, w, 3), results["rgb"].view(h, w, 3), results["albedo_rgb"].view(h, w, 3)]
                        if epoch < 0:
                            tb_ims += [visualize_depth(depth_)]
                        else:
                            tb_ims += [results["geo_shadows"].view(h, w, 1)]
                            if shadow_prior_available:
                                shadow_prior = torch.from_numpy(val_dataset.prior_shadows[i])
                                vals_to_penalize = metrics.differentiable_thresholding(results["geo_shadows"], 0.2) * (
                                1 - metrics.differentiable_thresholding(shadow_prior.to(results["geo_shadows"].device), 0.5))
                                tb_ims += [shadow_prior.view(h, w, 1), vals_to_penalize.view(h, w, 1)]
                            tb_ims += [visualize_depth(depth_)]
                        if i == 0:
                            load_ims_to_tensorboard(writer, f"train_{i:d}/gt_pred_depth", tb_ims, step)
                        if i == 1:
                            load_ims_to_tensorboard(writer, f"val_{i-1:d}/gt_pred_depth", tb_ims, step)

                        # save outputs to disk
                        if step > 0 and step % (2*save_freq) == 0:
                            if i in [0, 1]:
                                out_dir = os.path.join(log_dir, "val") if i > 0 else os.path.join(log_dir, "train")
                                save_outputs_to_images(val_dataset, data, results, out_dir, suffix=epoch)
                                if depth_prior_available:
                                    save_depth_priors_img(val_dataset, data, args.init_dsm_path, out_dir, external_conf_path=args.init_conf_path, suffix=epoch)

                        if i != 0 and args.gt_dir is not None:
                            # compute MAE
                            #try:
                            if "IARPA" in args.root_dir:
                                res = 0.3
                                aoi_id = args.root_dir.split("/")[-1].replace("_new", "")
                            elif "JAX" in args.root_dir:
                                res = 0.5
                                aoi_id = data["src_id"][:7]
                            else:
                                res = 0.3
                                aoi_id = args.root_dir.split("/")[-1].replace("_new", "")

                            unique_id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                            val_im_dir = os.path.join(log_dir, "val")
                            out_path = os.path.join(val_im_dir, f"dsm/tmp_pred_dsm_{unique_id}.tif")
                            _ = val_dataset.get_dsm_from_nerf_prediction(rays.cpu(), depth_.cpu(),
                                                                        dsm_path=out_path, resolution=res)
                            assert os.path.exists(out_path)
                            mae_ = compute_mae_and_save_dsm_diff(out_path, data["src_id"],
                                                                args.gt_dir, val_im_dir, 0, aoi_id,
                                                                save=False)
                            os.remove(out_path)
                            #except:
                            #    print("warning: MAE computation failed!")
                            #    mae_ = np.nan
                            for k in loss_dict.keys():
                                d_metrics[k].append(loss_dict[k])
                            d_metrics["psnr"].append(psnr_)
                            d_metrics["mae"].append(torch.Tensor([mae_]))

                    for k in d_metrics.keys():
                        if len(d_metrics[k]) > 0:
                            mean_val = torch.mean(torch.stack(d_metrics[k]))
                            writer.add_scalar(f"val/{k}", mean_val, step)

                train_dataset.training = True

            if step >= max_steps:
                print("training stops", flush=True)
                writer.close()
                exit()

            step += 1

        scheduler.step()
        if depth_prior_available:
            w_depth *= 0.8
