#!/bin/bash
#SBATCH --job-name=mpi_timing
#SBATCH --partition=main
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/stud_farr/mpi_timing/grid-%j.log
cd ~/boonta-mpi
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=$HOME/boonta-mpi
run() { timeout 900 .venv/bin/python ~/boonta-mpi/hangar/scripts/mpi/time_mpi.py "$@" 2>&1 | grep -E "^RESULT|Error:" | tail -1; }
run fp32 3x512 on 4096 32 0 algorithm.world_model_updates=0
for d in fp32 bf16; do for w in 3x512 2x512 2x256; do run $d $w on 4096 32 0 algorithm.world_model_updates=4; done; done
for d in fp32 bf16; do for w in 3x512 2x512 2x256; do for r in on off; do run $d $w $r 4096 32 1 algorithm.world_model_updates=0; done; done; done
for d in fp32 bf16; do run $d 3x512 on 16384 32 1 algorithm.world_model_updates=0; run $d 3x512 on 16384 32 1 algorithm.world_model_updates=4; done
echo DONE
