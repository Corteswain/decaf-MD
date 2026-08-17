#!/bin/bash

START=$1
END=$2

cwd=$(pwd)
if [ -z "$START" ] || [ -z "$END" ]; then
    echo "Usage: $0 START_ID END_ID"
    exit 1
fi

for skew in min max; do
	for entry in min max; do
#for skew in max; do
#	for entry in max; do
		srcfile="formatted/maxvar_${skew}skew/${entry}_entry/0.hdf5"
		workdir=${skew}_${entry}
		mkdir -p $workdir
		cp $srcfile simulate.py start_run.slurm $workdir
		cd ${cwd}/$workdir

		echo "===================================="
		echo "Processing dataset: $srcfile"
		
		
		sbatch --job-name=$(basename $workdir) --array=${START}-${END} start_run.slurm
		
		cd - > /dev/null
	done
done
