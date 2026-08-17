#!/bin/bash
#SBATCH --account=Berzelius-2026-62 
#SBATCH --gpus=1
#SBATCH --time=4:00:00
#SBATCH --partition=berzelius

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

cwd=$(pwd)
#echo "============================="
#echo "         SCRIPT:             "
#echo "============================="
#cat simulate.py
#echo "============================="
#echo "BEGINNING WORK in ${cwd}"
#echo "============================="

apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_3.0 --simtime 1 --boxsize 3.0 &
apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_3.5 --simtime 1 --boxsize 3.5 &
apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_4.0 --simtime 1 --boxsize 4.0 &
apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_4.5 --simtime 1 --boxsize 4.5 & 
wait

apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_5.0 --simtime 1 --boxsize 5.0 &
apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_5.5 --simtime 1 --boxsize 5.5 &
apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_6.0 --simtime 1 --boxsize 6.0 &
apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_6.5 --simtime 1 --boxsize 6.5 &
wait

apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_7.0 --simtime 1 --boxsize 7.0 &
apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_7.5 --simtime 1 --boxsize 7.5 &
apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_8.0 --simtime 1 --boxsize 8.0 &
apptainer exec --nv --bind ${cwd} openmm.sif python -u simulate.py --solvent tip3p --output output_size_8.5 --simtime 1 --boxsize 8.5 &
wait

echo "finished"
