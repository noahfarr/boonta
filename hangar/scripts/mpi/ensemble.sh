#!/bin/bash
#SBATCH --job-name=mpi_ensemble
#SBATCH --partition=main
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-39
#SBATCH --output=/home/stud_farr/mpi_sweep/logs/ensemble_%A_%a.log
# Pendulum with an ensemble of 5, 256 rollouts, horizons 15 and 30, where the single model collapsed.
# Variants: no penalty (the coefficient starts at 1e-9 and never moves), and the learned penalty toward
# target disagreements 0.003, 0.01 and 0.03. 5 seeds each, then imagination against reality at every checkpoint.
variants=("none" "0.003" "0.01" "0.03")
horizons=(15 30)
i=$SLURM_ARRAY_TASK_ID
seed=$((i % 5))
horizon=${horizons[$(((i / 5) % 2))]}
variant=${variants[$((i / 10))]}
if [ "$variant" = none ]; then
  penalty="recipe.initial_penalty=1e-9 recipe.penalty_learning_rate=0.0"
else
  penalty="algorithm.target_disagreement=$variant"
fi
run=/home/stud_farr/mpi_sweep/ensemble/penalty${variant}_horizon${horizon}_seed${seed}
rm -rf $run  # a requeued task starts over
cd ~/boonta-mpi-ensemble
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=$HOME/boonta-mpi-ensemble
overrides="seed=$seed algorithm.horizon=$horizon buffer.sample_batch_size=256 buffer.min_length_time_axis=256 $penalty"
.venv/bin/python -m hangar.train algorithm=mpi environment=gymnax/classic_control/pendulum "logger=[file,orbax]" \
  ++loggers.orbax.max_to_keep=200 num_steps=20000 num_epochs=100 $overrides hydra.run.dir=$run
.venv/bin/python ~/boonta-mpi/hangar/scripts/mpi/diagnose.py $run $overrides
