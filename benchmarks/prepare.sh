#!/usr/bin/env bash
# Check every piece and export the reference fronts.
cd "$(dirname "$0")"; FOLDER=$(pwd); source ./config.sh; mkdir -p logs
ok()   { echo "   [ok] $1"; }
fail() { echo "   [ERROR] $1"; exit 1; }

echo "1. Paths"
[ -x "$MATLAB" ]             && ok "MATLAB at $MATLAB"            || fail "MATLAB not found at $MATLAB (edit config.sh)"
[ -d "$PLATEMO/Algorithms" ] && ok "PlatEMO at $PLATEMO"          || fail "PlatEMO not found at $PLATEMO (edit config.sh)"
[ -f "$VENV/bin/activate" ]  && ok "Python environment at $VENV" || fail "Python environment not found at $VENV (edit config.sh)"
source "$VENV/bin/activate"

echo "2. Python"
python -c "import numpy, scipy, pymoo, multicorner" 2>/dev/null && ok "numpy, scipy, pymoo and multicorner" \
    || fail "missing libraries: run  pip install numpy scipy pymoo  and  pip install ..  (from this folder)"
python run_python_algorithms.py --test > logs/test.log 2>&1 && ok "Corner Tables in test mode" || fail "the Corner Tables test failed (see logs/test.log)"

echo "3. Python-MATLAB bridge (takes a few seconds)"
python -c "import matlab.engine; e = matlab.engine.start_matlab(); assert e.sqrt(16.0) == 4.0" > logs/bridge.log 2>&1 \
    && ok "Python can start MATLAB" || fail "the bridge does not work (see logs/bridge.log)"

echo "4. PlatEMO (takes a few seconds)"
"$MATLAB" -batch "cd('$FOLDER'); addpath(genpath('$PLATEMO')); addpath('$FOLDER'); [~,O,~] = platemo('algorithm',@NSGAIII,'problem',@DTLZ2,'M',3,'N',91,'maxFE',9100); [F,CV] = evaluate_platemo('DTLZ2',3,rand(5,12)); fprintf('TEST_OK %d %d\n', size(O,1), size(F,2));" > logs/platemo_test.log 2>&1
grep -q "TEST_OK" logs/platemo_test.log && ok "PlatEMO runs and evaluates problems" || fail "the PlatEMO test failed (see logs/platemo_test.log)"

echo "5. Reference fronts (takes a few minutes)"
"$MATLAB" -batch "cd('$FOLDER'); addpath(genpath('$PLATEMO')); addpath('$FOLDER'); export_fronts" > logs/export.log 2>&1
n=$(ls fronts 2>/dev/null | wc -l)
[ "$n" -eq 82 ] && ok "82 files in fronts/" || fail "expected 82 files in fronts/, found $n (see logs/export.log)"

echo
echo "All set. Now run:  bash run.sh"
