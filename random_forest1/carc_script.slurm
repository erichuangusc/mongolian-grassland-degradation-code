#!/bin/bash
#SBATCH --job-name=random_forest_train
#SBATCH --account=dilkina_1761
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# ======== environment setup ========
module purge
module load gcc/13.3.0

# conda environment (same pattern you used)
source /apps/conda/miniforge3/25.3.0/etc/profile.d/conda.sh
conda activate landcover




# ======== enter project location ========
cd /project2/dilkina_1761/landcover/random_forest1


# ======== run the experiment ========
export PYTHONPATH="$PWD:$PYTHONPATH"
python3 trainer_fs.py