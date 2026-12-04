#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

probe() {
  rule=$1
  regime=$2
  shift 2
  .venv/bin/boonta train -m algorithm=recurrent_ippo environment=oex/cellular_automata \
    environment.env_id=cellular_automata/$rule \
    num_steps=50_000_000 num_epochs=10 \
    'artisan=[vitals]' 'logger=[file]' \
    hydra.sweep.dir=sweeps/rq1_probe/$rule/$regime "$@"
}

for rule in day_and_night seeds anneal; do
  probe $rule fresh 'seed=range(10)'
  for run in sweeps/rq1/{static,mixed,dynamic}/[0-9]*; do
    regime=$(basename "$(dirname "$run")")
    seed=$(basename "$run")
    probe $rule $regime seed=$seed checkpoint=$run/algorithm_state/params \
      hydra.sweep.subdir=$seed
  done
done
