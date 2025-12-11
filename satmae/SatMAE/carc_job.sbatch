#!/bin/bash
#SBATCH --job-name=satmae_kubuqi_tc          # <--- CHANGED
#SBATCH --account=dilkina_1761
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=v100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

echo "=== job start $(date) on $(hostname) ==="
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "CUDA devices visible:"
nvidia-smi || echo "nvidia-smi failed or no GPU visible"

module purge
module load gcc/13.3.0

echo "=== activating conda env 'satmae' ==="
source /apps/conda/miniforge3/25.3.0/etc/profile.d/conda.sh || echo "conda.sh missing?"
conda activate satmae || echo "conda activate satmae failed, using system python"

echo "=== Python info ==="
which python3 || echo "python3 not found"
python3 --version || echo "python3 --version failed"
python3 -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())" || echo "torch import failed"

cd /project2/dilkina_1761/landcover/satmae/SatMAE || { echo 'cd to SatMAE failed'; exit 1; }

mkdir -p logs
mkdir -p /project2/dilkina_1761/landcover/experiment

# output dir for KUBUQI run   
OUTDIR=/project2/dilkina_1761/landcover/experiment/satmae_kubuqi_temporal_tc_hc

echo "=== running main_finetune.py ==="
echo "OUTDIR=${OUTDIR}"

python3 main_finetune.py --output_dir "${OUTDIR}" --log_dir "${OUTDIR}" --batch_size 8 --accum_iter 4 --model vit_base_patch16 --epochs 30 --blr 2e-4 --layer_decay 0.75 --weight_decay 0.05 --drop_path 0.2 --reprob 0.25 --mixup 0.8 --cutmix 1.0 --model_type temporal --dataset_type temporal --input_size 224 --patch_size 16 --nb_classes 2 --wandb satmae_kubuqi --finetune ../satmae-vitbase-multispec-pretrain/model.safetensors --train_path data/kubuqi_temporal_tc_hc/train_2classes.csv --test_path data/kubuqi_temporal_tc_hc/val_2classes.csv   

echo "=== job end $(date) ==="



