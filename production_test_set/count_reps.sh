#!/bin/bash

BASE="output"
missing=0

for mol_dir in "$BASE"/mol_*; do
    file="$mol_dir/rep_15/trajectory.pdb"

    if [ ! -f "$file" ]; then
        echo "Missing: $mol_dir/rep_15/trajectory.pdb"
        ((missing++))
    fi
done

echo "--------------------"
echo "Total missing: $missing"
