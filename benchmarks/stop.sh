#!/usr/bin/env bash
# Stop the benchmark. What has been saved stays saved; run  bash run.sh  to resume.
cd "$(dirname "$0")"
pkill -f "run_python_algorithms.py"; pkill -f "run_platemo"
sleep 3; pkill -f "MATLAB"                        # hidden MATLAB instances started by Python
rm -f results/*/*.tmp results/*/*.tmp.csv         # writes interrupted halfway
echo "Benchmark stopped."
