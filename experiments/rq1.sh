#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

variants=cellular_automata/game_of_life,cellular_automata/highlife,cellular_automata/maze,cellular_automata/life_34,cellular_automata/coagulations,cellular_automata/walled_cities

train() {
  regime=$1
  shift
  .venv/bin/boonta train -m algorithm=recurrent_ippo environment=oex/cellular_automata \
    num_steps=300_000_000 num_epochs=30 'seed=range(10)' \
    'artisan=[checkpoint,vitals]' 'logger=[dashboard,orbax,file]' \
    hydra.sweep.dir=sweeps/rq1/$regime "$@"
}

train static environment.env_id=cellular_automata/game_of_life
train mixed "environment.env_id=[$variants]"
train dynamic "environment.env_id=[$variants]" curriculum=cycle curriculum.steps_per_variant=50_000_000
