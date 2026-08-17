#!/bin/bash

BASE="output"

echo "Renaming ONLY rep_0 -> rep_5"

for mol_dir in "$BASE"/mol_*; do
    src="$mol_dir/rep_0"
    dst="$mol_dir/rep_5"

    if [ -d "$src" ]; then

        if [ -d "$dst" ]; then
            echo "WARNING: $dst already exists, skipping $mol_dir"
            continue
        fi

        mv "$src" "$dst"
        echo "Renamed: $mol_dir/rep_0 -> rep_5"
    else
        echo "No rep_0 in $mol_dir"
    fi
done

echo "Done."
