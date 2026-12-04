#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

variants=cellular_automata/game_of_life,cellular_automata/highlife,cellular_automata/maze,cellular_automata/life_34,cellular_automata/coagulations,cellular_automata/walled_cities

for run in sweeps/rq1/{static,mixed,dynamic}/[0-9]*; do
  regime=$(basename "$(dirname "$run")")
  seed=$(basename "$run")
  .venv/bin/boonta evaluate -m algorithm=recurrent_ippo environment=oex/cellular_automata \
    environment.env_id=$variants \
    checkpoint=$run/algorithm_state/params \
    '~artisans.render' +artisans.gauntlet.num_games=2048 'logger=[file]' \
    hydra.sweep.dir=sweeps/rq1_rescore/$regime/$seed \
    'hydra.sweep.subdir=${environment.env_id}'
done
