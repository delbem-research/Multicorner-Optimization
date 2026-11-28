#!/usr/bin/env bash
# Start the benchmark in the background, after prepare.sh.
#   bash run.sh               -> PlatEMO algorithms + Corner Tables
#   bash run.sh MaOEACS       -> only the reimplemented MaOEA-CS
#   bash run.sh CornerTables  -> only Corner Tables
# It can be run again after an interruption: runs already saved are skipped.
cd "$(dirname "$0")"; FOLDER=$(pwd); source ./config.sh; mkdir -p logs
ALG="${1:-}"
if pgrep -f "run_python_algorithms.py|run_platemo" > /dev/null; then
    echo "A benchmark is already running. See  bash status.sh  (or stop it with  bash stop.sh)."; exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one computing thread per process
if [ -z "$ALG" ]; then
    for p in $(seq 1 "$PARTS_PLATEMO"); do
        nohup "$MATLAB" -singleCompThread -batch "cd('$FOLDER'); addpath(genpath('$PLATEMO')); addpath('$FOLDER'); part = $p; parts = $PARTS_PLATEMO; run_platemo" > "logs/platemo_$p.log" 2>&1 &
    done
    ALG="CornerTables"
fi
for p in $(seq 1 "$PARTS"); do
    nohup "$VENV/bin/python" run_python_algorithms.py --platemo "$PLATEMO" --algorithm "$ALG" --part "$p" --parts "$PARTS" > "logs/${ALG}_$p.log" 2>&1 &
done
echo "Benchmark started: $PARTS processes of $ALG$( [ -z "${1:-}" ] && echo " and $PARTS_PLATEMO of PlatEMO")."
echo "Follow it with:  bash status.sh"
