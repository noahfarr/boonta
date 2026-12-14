#!/bin/bash
#SBATCH --job-name=mpi_pendulum
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-59%20
#SBATCH --output=/home/stud_farr/mpi_sweep/logs/%A_%a.log
# 4 rollout counts x 3 horizons x 5 seeds, 20k real steps each, one environment.
# The warm-up is fixed at 256 real steps, so the rollout count does not also delay the first update.
rollouts=(256 1024 4096 16384)
horizons=(5 15 30)
i=$SLURM_ARRAY_TASK_ID
seed=$((i % 5))
horizon=${horizons[$(((i / 5) % 3))]}
count=${rollouts[$((i / 15))]}
name=rollouts${count}_horizon${horizon}_seed${seed}
cd ~/boonta-mpi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name --format=csv,noheader
.venv/bin/python -m hangar.train algorithm=mpi environment=gymnax/classic_control/pendulum logger=file \
  seed=$seed algorithm.horizon=$horizon buffer.sample_batch_size=$count buffer.min_length_time_axis=256 \
  hydra.run.dir=/home/stud_farr/mpi_sweep/runs/$name
