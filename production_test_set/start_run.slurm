#!/bin/bash
#SBATCH --account=Berzelius-2026-62
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --partition=berzelius
#SBATCH --array=338-338   # <-- will be overridden at submission

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

cwd=$(pwd)

# Molecule index from array
IDX=${SLURM_ARRAY_TASK_ID}

echo "Running molecule ${IDX}"

apptainer exec --nv --bind ${cwd} ../openmm.sif \
    python -u simulate.py \
    --start_id ${IDX} \
    --end_id $((IDX+1)) \
    --replicas 5 



##!/bin/bash
##SBATCH --account=Berzelius-2026-62
##SBATCH --gpus=1
##SBATCH --time=01:00:00
##SBATCH --partition=berzelius
#
#export PYTHONUNBUFFERED=1
#export CUDA_VISIBLE_DEVICES=0
#
#cwd=$(pwd)
##echo "============================="
#first=$1
#last=$2
#
#echo $first
#echo $last
#
#apptainer exec --nv --bind ${cwd} ../openmm.sif python -u simulate.py --start_id ${first} --end_id ${last} --replicas 10
