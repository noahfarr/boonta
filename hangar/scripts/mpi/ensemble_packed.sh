#!/bin/bash
#SBATCH --job-name=mpi_ensemble
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --output=/home/stud_farr/mpi_sweep/logs/ensemble_packed_%A_%a.log
# The ensemble sweep of ensemble.sh, one (variant, horizon) per job with its 5 seeds at once on one GPU.
# A seed whose run directory exists already ran, or is running, under ensemble.sh, so it is skipped.
variants=("none" "0.003" "0.01" "0.03")
horizons=(15 30)
g=$SLURM_ARRAY_TASK_ID
horizon=${horizons[$((g % 2))]}
variant=${variants[$((g / 2))]}
if [ "$variant" = none ]; then
  penalty="recipe.initial_penalty=1e-9 recipe.penalty_learning_rate=0.0"
else
  penalty="algorithm.target_disagreement=$variant"
fi
cd ~/boonta-mpi-ensemble
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 PYTHONPATH=$HOME/boonta-mpi-ensemble
for seed in 0 1 2 3 4; do
  run=/home/stud_farr/mpi_sweep/ensemble/penalty${variant}_horizon${horizon}_seed${seed}
  [ -e $run ] && continue
  overrides="seed=$seed algorithm.horizon=$horizon buffer.sample_batch_size=256 buffer.min_length_time_axis=256 $penalty"
  (
    .venv/bin/python -m hangar.train algorithm=mpi environment=gymnax/classic_control/pendulum "logger=[file,orbax]" \
      ++loggers.orbax.max_to_keep=200 num_steps=20000 num_epochs=100 $overrides hydra.run.dir=$run
    .venv/bin/python ~/boonta-mpi/hangar/scripts/mpi/diagnose.py $run $overrides
  ) > /home/stud_farr/mpi_sweep/logs/ensemble_${variant}_${horizon}_${seed}.log 2>&1 &
  sleep 2  # so the runs do not race to create the same directories
done
wait
