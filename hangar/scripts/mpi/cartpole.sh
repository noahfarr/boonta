#!/bin/bash
#SBATCH --job-name=mpi_cartpole
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-5
#SBATCH --output=/home/stud_farr/mpi_sweep/logs/cartpole_%A_%a.log
# DMC cartpole swingup, 100k real steps, one environment, one update per real step as on Pendulum,
# logged every 200 steps. 3 rollout counts x 2 horizons; each job runs its 5 seeds at once on one GPU,
# because the cluster allows 3 GPUs per user and one-environment runs use a fraction of one.
rollouts=(256 1024 4096)
horizons=(5 15)
i=$SLURM_ARRAY_TASK_ID
horizon=${horizons[$((i % 2))]}
count=${rollouts[$((i / 2))]}
mkdir -p /home/stud_farr/mpi_sweep/cartpole
cd ~/boonta-mpi
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.18
for seed in 0 1 2 3 4; do
  run=/home/stud_farr/mpi_sweep/cartpole/rollouts${count}_horizon${horizon}_seed${seed}
  .venv/bin/python -m hangar.train algorithm=mpi environment=mujoco_playground/dm_control_suite/cartpole_swingup logger=file \
    seed=$seed algorithm.horizon=$horizon buffer.sample_batch_size=$count buffer.min_length_time_axis=256 \
    num_steps=100000 num_epochs=500 podracer.config.rollout_length=1 hydra.run.dir=$run > $run.log 2>&1 &
done
mkdir -p /home/stud_farr/mpi_sweep/cartpole
wait
