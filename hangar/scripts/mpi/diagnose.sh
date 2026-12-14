#!/bin/bash
#SBATCH --job-name=mpi_diagnose
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-19%20
#SBATCH --output=/home/stud_farr/mpi_sweep/logs/diagnose_%A_%a.log
# Pendulum, 20k real steps, a checkpoint every 200 steps, then imagination against reality at every checkpoint.
# The settings: (256, 15) stayed stable, (4096, 15) and (4096, 30) collapsed late, (4096, 5) is the short-horizon control.
settings=("256 15" "4096 15" "4096 30" "4096 5")
i=$SLURM_ARRAY_TASK_ID
seed=$((i % 5))
read count horizon <<< "${settings[$((i / 5))]}"
run=/home/stud_farr/mpi_sweep/diagnose/rollouts${count}_horizon${horizon}_seed${seed}
cd ~/boonta-mpi
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=$HOME/boonta-mpi
overrides="seed=$seed algorithm.horizon=$horizon buffer.sample_batch_size=$count buffer.min_length_time_axis=256"
.venv/bin/python -m hangar.train algorithm=mpi environment=gymnax/classic_control/pendulum "logger=[file,orbax]" \
  ++loggers.orbax.max_to_keep=200 num_steps=20000 num_epochs=100 $overrides hydra.run.dir=$run
.venv/bin/python ~/boonta-mpi/hangar/scripts/mpi/diagnose.py $run $overrides
