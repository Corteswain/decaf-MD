#!/bin/bash

# Usage:
# ./submit_jobs.sh START END
# Example:
# ./submit_jobs.sh 0 300

#START=$1
#END=$2
#CHUNK=2
#
#if [ -z "$START" ] || [ -z "$END" ]; then
#    echo "Usage: $0 START_ID END_ID"
#    exit 1
#fi
#
#echo "Submitting jobs from $START to $END (chunk size = $CHUNK)"
#
#for ((i=$START; i<$END; i+=CHUNK)); do
#    j=$((i + CHUNK))
#
#    # Ensure we don't exceed END
#    if [ $j -gt $END ]; then
#        j=$END
#    fi
#
#    echo "Submitting job: $i -> $j"
#
#    sbatch start_run.slurm $i $j
#done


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
