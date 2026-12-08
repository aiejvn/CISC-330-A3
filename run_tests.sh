#!/bin/bash
# Runs all tests and the Task 1 to 6 figures (a few seconds):   bash run_tests.sh
# AI use: written with help from Claude (Anthropic), Nov-Dec 2026; reviewed and tested by the group.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1      # keeps __pycache__ folders out of the code folder
status=0
for script in tests/test_utilities.py tests/test_task1_registration.py tests/test_task2_workspace.py \
              tests/test_task3_kinematics.py tests/test_task4_max_error.py tests/test_task5_needle_calibration.py \
              tests/test_task6_marker_localization.py \
              run_task1_transform.py run_task2_workspace.py run_task3_kinematics.py run_task4_max_error.py \
              run_task5_needle_calibration.py run_task6_marker_localization.py; do
    echo "=== $script"
    python3 "$script" || status=1
done
exit $status
