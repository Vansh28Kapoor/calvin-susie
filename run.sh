#!/bin/bash
#SBATCH --job-name=susie_aug_policy_train20_step20
#SBATCH --output=jobs/susie_aug_policy_train20_step20.%j.out
#SBATCH --error=jobs/susie_aug_policy_train20_step20.%j.err
#SBATCH --partition=general
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --constraint='L40S'


export NCCL_P2P_DISABLE=1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate susie-calvin

export MPLBACKEND=Agg
export DISPLAY=""
export QT_QPA_PLATFORM=xcb
export OPENCV_VIDEOIO_PRIORITY_MSMF=0
export OPENCV_VIDEOIO_PRIORITY_INTEL_MFX=0

# Set JAX flags to avoid compilation cache issues
mkdir -p /tmp/jax_cache
export XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_gpu_enable_triton_softmax_fusion=false --xla_gpu_triton_gemm_any=false"
export JAX_COMPILATION_CACHE_DIR="/tmp/jax_cache"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
export TF_FORCE_GPU_ALLOW_GROWTH=true

# Clear any existing cache to avoid corruption
rm -rf /tmp/jax_cache/*

export DIFFUSION_MODEL_CHECKPOINT=checkpoints/diffusion_model
# export LC_POLICY_CHECKPOINT=susie_lcbc_trained_checkpoints/jaxrl_m_calvin_lcbc/_20251025_104227
export LC_POLICY_CHECKPOINT=Direct_concat/checkpoint_500000
export NUM_EVAL_SEQUENCES=100

echo "Evaluating Language-Conditioned SUSIE Policy..."
echo "Diffusion Model Checkpoint: $DIFFUSION_MODEL_CHECKPOINT"
echo "LC Policy Checkpoint: $LC_POLICY_CHECKPOINT"
echo "Number of evaluation sequences: $NUM_EVAL_SEQUENCES"

python calvin_models/calvin_agent/evaluation/evaluate_policy_lc_diffusion.py \
    --dataset_path mini_dataset \
    --custom_model