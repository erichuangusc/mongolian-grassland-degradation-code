# Random Forest pipeline

Code Author: Xiaoya Zhou

README Author: Xinyang Xu

*Note: the complete codebase with data are located in landcover/ in USC CARC*

## File explanation
- `data_loader.py`: build `cache_rf`. (If exists, the code will just check the data integrity and rebuild if needed.) Run this python script first. 
- `trainer.py`: main RF trainer using cached shards; temporal train/test split, forward-selection over TC features, and feature importance. 
- `trainer_fs.py`: east_mn-specific trainer. This is based on the new task after the final presentation. 
- `trainer_kubuqi.py`: kubuqi-only trainer (Do not actually need to run this.   `trainer.py` already trains kubuqi).
- `eda.py`: Generate eda reports. 
- `*.slurm`: slurm scripts for USC CARC. 
- `logs/`: Run histories on USC CARC. 

## Run our script on USC CARC
- Go to our CARC folder at `landcover/`. All the data is there. 
- Run data load like this (creates `cache_rf/`):
   ```bash
   cd random_forest1
   export PYTHONPATH="$PWD:$PYTHONPATH"
   python - <<'PY'
   from data_loader import load_classification_data
   load_classification_data(area="kubuqi", add_tc=True, force_rebuild=False, build_only=True)
   PY
   ```
- Train:
   ```bash
   python trainer.py
   python trainer_fs.py # east_mn-focused trainer, as mentioned in file explanation.
   ```
   Each script reads shards from `cache_rf/<area>/`.
   Slurm outputs go to `logs/`.
## EDA report
For Kubuqi: 
```bash
python eda.py --area kubuqi --outdir reports/kubuqi --make_plots
```
For Gobi
```bash
python eda.py --area gobi --outdir reports/gobi --make_plots
```


# SatMAE pipeline

Code Author: Xiaoya Zhou

README Author: Eric Huang

*Note: the complete codebase with data are located in landcover/ in USC CARC*

## File explanation

main_finetune.py (and main_finetune-checkpoint.py):
- The main script for fine-tuning a pre-trained model for classification (e.g., Vegetation vs. Bare Ground).

main_pretrain.py:
- The main script for pre-training the SatMAE model using Self-Supervised Learning

prepare-checkpoint.py (The Data Builder):
- A crucial pre-processing script that converts raw satellite rasters into the clean training dataset.

engine_finetune.py
- Defines how to train the classification model.

engine_pretrain.py
- Defines how to pre-train the model.

data_loader.py
- A library of helper functions for reading raw data.

models_vit_temporal.py (and -checkpoint.py):
- The specific model used for your Kubuqi/East MN experiments.

carc_job.sbatch
- The submission script for the Kubuqi region experiment.

carc-checkpoint.sbatch
- The submission script for the East MN (Mongolia) region experiment.

## Create conda environment

```
conda env create -f env-checkpoint.yml

conda activate sat_env
```

## Before training

Run these two commands to generate the tiled datasets from the raw exports directory
```
python3 prepare.py --area kubuqi --chip 224 --stride 224 --min-conf 0.60
python3 prepare.py --area east_mn --chip 224 --stride 224 --min-conf 0.60
```

## Running our experiments on USC Carc

Experiment 1: Kubuqi

Run
```
sbatch carc_job.sbatch
```

Experiment 2: East_MN

Run
```
sbatch carc-checkpoint.sbatch
```

## Extra notes

To monitor the training logs, they are saved to the logs/ directory defined in the .sbatch files.

WandB, if enabled, metrics are logged to the project specified by the --wandb

## Acknowledgement
According to the code author and per professor's requirement, AI acknowledgements are shown in preliminary project report. 
