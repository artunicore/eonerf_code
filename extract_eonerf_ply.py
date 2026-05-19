import argparse
import sys
import torch
import numpy as np

from radiance_fields.eonerf import EONerfMLP
from opt import get_opts
from datasets.satellite import count_training_images


def save_ply(path, points, colors=None):
    if colors is None:
        colors = np.ones_like(points) * 0.8

    colors = np.clip(colors * 255, 0, 255).astype(np.uint8)

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for p, c in zip(points, colors):
            f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n")


def query_density(model, x):
    if hasattr(model, "query_density"):
        sigma = model.query_density(x)
    elif hasattr(model, "density"):
        sigma = model.density(x)
    else:
        out = model(x)
        if isinstance(out, dict):
            sigma = out.get("sigma", out.get("density"))
        else:
            sigma = out[..., -1:]

    if isinstance(sigma, tuple):
        sigma = sigma[0]

    return sigma.reshape(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", default="eonerf_pointcloud.ply")
    parser.add_argument("--gpu_id", type=int, default=0)

    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--chunk", type=int, default=262144)
    parser.add_argument("--sigma_threshold", type=float, default=10.0)
    parser.add_argument("--max_points", type=int, default=2000000)

    known_args, remaining = parser.parse_known_args()

    sys.argv = [sys.argv[0]] + remaining
    args = get_opts()

    device = torch.device(f"cuda:{known_args.gpu_id}" if torch.cuda.is_available() else "cpu")

    scene_aabb = torch.tensor(
        [-1., -1., -1., 1., 1., 1.],
        dtype=torch.float32,
        device=device
    )

    n_input_images = count_training_images(args.root_dir)

    model = EONerfMLP(
        n_input_images,
        radiometric_normalization=args.radiometric_normalization
    ).to(device)

    ckpt = torch.load(known_args.ckpt, map_location=device)

    print("Checkpoint keys:", ckpt.keys())

    if "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif "radiance_field_state_dict" in ckpt:
        state = ckpt["radiance_field_state_dict"]
    else:
        state = ckpt

    model.load_state_dict(state, strict=False)
    model.eval()

    print("Sampling density volume...")

    res = known_args.resolution
    xs = torch.linspace(scene_aabb[0], scene_aabb[3], res, device=device)
    ys = torch.linspace(scene_aabb[1], scene_aabb[4], res, device=device)
    zs = torch.linspace(scene_aabb[2], scene_aabb[5], res, device=device)

    points_all = []

    with torch.no_grad():
        for zi, z in enumerate(zs):
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            zz = torch.full_like(xx, z)

            pts = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)

            sigmas = []
            for i in range(0, pts.shape[0], known_args.chunk):
                sigma = query_density(model, pts[i:i + known_args.chunk])
                sigmas.append(sigma)

            sigmas = torch.cat(sigmas, dim=0)
            mask = torch.isfinite(sigmas) & (sigmas > known_args.sigma_threshold)

            selected = pts[mask]

            if selected.numel() > 0:
                points_all.append(selected.cpu().numpy())

            if zi % 20 == 0:
                print(f"slice z {zi + 1}/{res}")

    if not points_all:
        raise RuntimeError(
            "Nenhum ponto encontrado. Tente reduzir --sigma_threshold, por exemplo 1.0 ou 0.1."
        )

    points = np.concatenate(points_all, axis=0)

    if len(points) > known_args.max_points:
        idx = np.random.choice(len(points), known_args.max_points, replace=False)
        points = points[idx]

    z = points[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-8)
    colors = np.stack([z_norm, z_norm, z_norm], axis=1)

    save_ply(known_args.out, points, colors)

    print(f"PLY salvo em: {known_args.out}")
    print(f"Total de pontos: {len(points)}")
    print(f"Sigma threshold usado: {known_args.sigma_threshold}")


if __name__ == "__main__":
    main()