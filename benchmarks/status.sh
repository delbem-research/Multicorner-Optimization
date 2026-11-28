#!/usr/bin/env bash
# Show the progress of the benchmark.
cd "$(dirname "$0")"
echo "Files saved per algorithm (each needs 1230):"
for d in results/*/; do [ -d "$d" ] && printf "   %-15s %5d\n" "$(basename "$d")" "$(ls "$d" | wc -l)"; done
echo
echo "Running processes: PlatEMO $(pgrep -fc run_platemo) | Python (CornerTables or MaOEACS) $(pgrep -fc run_python_algorithms.py)"
echo
echo "Last lines of each log:"
for f in logs/*.log; do [ -f "$f" ] && { echo "--- $f"; tail -n 2 "$f"; }; done
