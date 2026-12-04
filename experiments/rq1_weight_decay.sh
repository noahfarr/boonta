#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

weight_decay=${1:-1.0}
seeds=${2:-10}
root=sweeps/rq1_weight_decay
variants=cellular_automata/game_of_life,cellular_automata/highlife,cellular_automata/maze,cellular_automata/life_34,cellular_automata/coagulations,cellular_automata/walled_cities

train() {
  regime=$1
  shift
  .venv/bin/boonta train -m algorithm=recurrent_ippo environment=oex/cellular_automata \
    num_steps=300_000_000 num_epochs=30 "seed=range($seeds)" \
    +optimizer.weight_decay=$weight_decay \
    'artisan=[checkpoint,vitals]' 'logger=[orbax,file]' \
    hydra.sweep.dir=$root/train/$regime "$@"
}

train dynamic "environment.env_id=[$variants]" curriculum=cycle curriculum.steps_per_variant=50_000_000
train mixed "environment.env_id=[$variants]"
train static environment.env_id=cellular_automata/game_of_life

for run in $root/train/{static,mixed,dynamic}/[0-9]*; do
  regime=$(basename "$(dirname "$run")")
  seed=$(basename "$run")
  .venv/bin/boonta evaluate -m algorithm=recurrent_ippo environment=oex/cellular_automata \
    environment.env_id=$variants \
    checkpoint=$run/algorithm_state/params \
    +optimizer.weight_decay=$weight_decay \
    '~artisans.render' +artisans.gauntlet.num_games=2048 'logger=[file]' \
    hydra.sweep.dir=$root/rescore/$regime/$seed \
    'hydra.sweep.subdir=${environment.env_id}'
done

probe() {
  rule=$1
  regime=$2
  shift 2
  .venv/bin/boonta train -m algorithm=recurrent_ippo environment=oex/cellular_automata \
    environment.env_id=cellular_automata/$rule \
    num_steps=50_000_000 num_epochs=10 \
    +optimizer.weight_decay=$weight_decay \
    'artisan=[vitals]' 'logger=[file]' \
    hydra.sweep.dir=$root/probe/$rule/$regime "$@"
}

for rule in day_and_night seeds; do
  probe $rule fresh "seed=range($seeds)"
  for run in $root/train/{static,mixed,dynamic}/[0-9]*; do
    regime=$(basename "$(dirname "$run")")
    seed=$(basename "$run")
    probe $rule $regime seed=$seed checkpoint=$run/algorithm_state/params \
      hydra.sweep.subdir=$seed
  done
done
