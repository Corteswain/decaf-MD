#!/bin/bash

START=$1
END=$2

if [ -z "$START" ] || [ -z "$END" ]; then
    echo "Usage: $0 START_ID END_ID"
    exit 1
fi

# Slurm arrays are inclusive → subtract 1
#ARRAY_END=$((END - 1))
ARRAY_END=$((END))

echo "Submitting array job: ${START}-${ARRAY_END}"

sbatch --array=${START}-${ARRAY_END} start_run.slurm
