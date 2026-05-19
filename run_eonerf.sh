#!/bin/bash

# run EO-NeRF by Roger Marí
# full paper: "Multi-Date Earth Observation NeRF: The Detail Is in the Shadows" (CVPR Workshops 2023)

timestamp=$(date +"%Y-%m-%d_%H-%M-%S")

# ============================================================
# USAGE
# ============================================================
#
# treino novo:
#   bash run_eonerf.sh JAX_068 teste
#
# resume:
#   bash run_eonerf.sh JAX_068 teste \
#     ./eonerf_outputs/logs/EXP/ckpts/epoch=27.ckpt \
#     EXP
#
# ============================================================

# input args
aoi_id=$1
suffix=$2
resume_ckpt=$3
resume_exp_name=$4

if [ -z "$aoi_id" ]; then
  echo "Erro: informe o AOI."
  exit 1
fi

# ============================================================
# INPUT INTERATIVO: steps extras
# ============================================================

echo ""
read -p "Quantos steps adicionais deseja treinar? " extra_steps

if ! [[ "$extra_steps" =~ ^[0-9]+$ ]]; then
  echo "Erro: informe um número inteiro."
  exit 1
fi

# ============================================================
# HYPERPARAMS
# ============================================================

dataset=JAX_RGB
gpu_id=0
downsample_factor=2
n_samples=128
n_importance=0
fc_units=256
batch_size=1024

# total de steps desejados
training_iters=$extra_steps

# ============================================================
# PATHS
# ============================================================

datasetdir=/home/flavio/projetos/eonerf_artu/eonerf_code/datasets/Datasets

root_dir=$datasetdir"/SatNeRF/root_dir/crops_rpcs_ba_v2/"$aoi_id
cache_dir=$datasetdir"/SatNeRF/cache_dir_utm/crops_rpcs_ba_v2/"$aoi_id"_ds"$downsample_factor
img_dir=$datasetdir"/DFC2019/Track3-RGB-crops/"$aoi_id
gt_dir=$datasetdir"/DFC2019/Track3-Truth"

shadow_masks_dir=$datasetdir"/DFC2019/Shadows-pred_v2/Track3-RGB-crops/"$aoi_id

# ============================================================
# OUTPUTS
# ============================================================

out_dir="/home/flavio/projetos/eonerf_artu/eonerf_code/eonerf_outputs"

logs_dir=$out_dir/logs
ckpts_dir=$out_dir/ckpts
errs_dir=$out_dir/errs

mkdir -p "$errs_dir"

# ============================================================
# EXP NAME
# ============================================================

model="eo-nerf"

if [ -n "$resume_exp_name" ]; then
  exp_name=$resume_exp_name
else
  exp_name="$timestamp"_"$aoi_id"_"$dataset"_eonerf
fi

# ============================================================
# MODEL ARGS
# ============================================================

extra_args="--model $model \
  --img_downscale $downsample_factor \
  --max_train_steps $training_iters \
  --fc_units $fc_units \
  --n_samples $n_samples \
  --n_importance $n_importance \
  --geometric_shadows \
  --radiometric_normalization \
  --batch_size $batch_size"

# ============================================================
# OPTIONAL SHADOW SUPERVISION
# ============================================================

# exp_name="$exp_name"_9views_shadowsupervision
# extra_args="$extra_args --subset_Nviews 9 --shadow_masks_dir $shadow_masks_dir"

# ============================================================
# ERROR LOG
# ============================================================

errs=$errs_dir/"$exp_name"_errors.txt
echo -n "" > "$errs"

# ============================================================
# COMMAND
# ============================================================

cmd="python3 train_eonerf.py \
  --exp_name $exp_name \
  --root_dir $root_dir \
  --img_dir $img_dir \
  --cache_dir $cache_dir \
  --ckpts_dir $ckpts_dir \
  --logs_dir $logs_dir \
  --gt_dir $gt_dir \
  --gpu_id $gpu_id \
  $extra_args"

# ============================================================
# RESUME
# ============================================================

if [ -n "$resume_ckpt" ]; then

  if [ ! -f "$resume_ckpt" ]; then
    echo "Erro: checkpoint não encontrado:"
    echo "$resume_ckpt"
    exit 1
  fi

  cmd="$cmd --resume_ckpt $resume_ckpt"

  echo ""
  echo "========================================"
  echo "MODO RESUME"
  echo "========================================"
  echo "Checkpoint: $resume_ckpt"
  echo "Exp name : $exp_name"
  echo "Extra steps: $extra_steps"
  echo "========================================"

else

  echo ""
  echo "========================================"
  echo "MODO TREINO NOVO"
  echo "========================================"
  echo "Exp name : $exp_name"
  echo "Steps: $extra_steps"
  echo "========================================"

fi

# ============================================================
# EXECUTE
# ============================================================

echo ""
echo "Comando final:"
echo "$cmd"
echo ""

eval "$cmd" 2>&1 | tee -a "$errs"