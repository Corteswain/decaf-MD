#!/bin/bash
#SBATCH --account=Berzelius-2026-62
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --partition=berzelius
#SBATCH --output=slurm_%A_%a.out
#SBATCH --array=0-0   # overridden at submission

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

cwd=$(pwd)

IDX=${SLURM_ARRAY_TASK_ID}

echo "Running molecule ${IDX}"
echo "Working dir: ${cwd}"

apptainer exec --nv --bind ${cwd} /proj/berzelius-2026-62/users/x_ribec/decaf-MD/openmm.sif \
    python -u simulate.py \
    --start_id ${IDX} \
    --end_id $((IDX+1)) \
    --start_rep 6 \
    --end_rep 10 \
    --simtime 2 


mv slurm_${$SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out ${workdir}/.
