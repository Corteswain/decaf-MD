from multiprocessing import Pool
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AddHs
import sys
import argparse
sys.path.append("/proj/berzelius-2026-62/users/x_ribec/decaf-MD/")
from dataloading.data import GraphDataset
import numpy as np
import openmm as mm
import openmm.app as app
from openmm import unit, Vec3
from openmmforcefields.generators import GAFFTemplateGenerator
#from openmmforcefields.generators import SMIRNOFFTemplateGenerator
from openff.toolkit.topology import Molecule
from openmm.app import Topology, Modeller, ForceField
import os
import datetime as dt
import logging





parser = argparse.ArgumentParser()
parser.add_argument("--solvent", type=str, choices=["none", "vacuum", "tip4p", "tip3p"], default="none", help="Choose the solvation environment for this simulation")
parser.add_argument("--device", type=int, default=0)
parser.add_argument("--output", type=str, default="output", help="Choose a directory into which to write the output")
parser.add_argument("--simtime", type=float, default=1, help="Choose the simulation time in nanoseconds")
parser.add_argument("--start_id", type=int, required=True)
parser.add_argument("--end_id", type=int, required=True)
parser.add_argument("--start_rep", type=int, default=1)
parser.add_argument("--end_rep", type=int, default=5)
args = parser.parse_args()

output_dir = args.output

temperature = 300 * unit.kelvin
timestep = 2 * unit.femtoseconds
simulation_time = args.simtime * unit.nanoseconds
pressure = 1 * unit.bar

steps = int(simulation_time / timestep)
box_size_nm = 10


data_path = Path("./")  # adjust
dataset = GraphDataset.load(data_path, transform=None)
mols = dataset._data

start_id = args.start_id
end_id = args.end_id
start_rep = args.start_rep
end_rep = args.end_rep


def run_simulation(task):
    mol_idx, rep = task

    try:
        mol = mols[mol_idx]

        mol_output_dir = os.path.join(output_dir, f"mol_{mol_idx}", f"rep_{rep}")
        os.makedirs(mol_output_dir, exist_ok=True)

        time0 = dt.datetime.now()

        rdmol = mol.to_rdkit()

        if mol.n_conformers > 1:
            weights = np.array(mol.conf_weights)
            weights = weights / weights.sum()
            conf_id = np.random.choice(mol.n_conformers, p=weights)
        else:
            conf_id = 0

        print(f"[Mol {mol_idx} | Rep {rep}] Conformer {conf_id}")

        rdmol = AddHs(rdmol, addCoords=True)

        Chem.AssignAtomChiralTagsFromStructure(rdmol)
        Chem.AssignStereochemistry(rdmol, force=True, cleanIt=True)

        off_mol = Molecule.from_rdkit(
            rdmol,
            allow_undefined_stereo=True
        )

        ligand_top = off_mol.to_topology().to_openmm()
        positions = off_mol.conformers[conf_id].to_openmm()

        forcefield = ForceField("amber14/tip3p.xml")
        gaff = GAFFTemplateGenerator(molecules=[off_mol])
        forcefield.registerTemplateGenerator(gaff.generator)

        modeller = Modeller(ligand_top, positions)

        if args.solvent == "tip3p":
            modeller.addSolvent(
                forcefield,
                model="tip3p",
                boxSize=Vec3(box_size_nm, box_size_nm, box_size_nm) * unit.nanometer
            )
        elif args.solvent == "tip4p":
            modeller.addSolvent(
                forcefield,
                model="tip4p",
                boxSize=Vec3(box_size_nm, box_size_nm, box_size_nm) * unit.nanometer
            )

        topology = modeller.topology
        positions = modeller.positions
        # Save starting configuration (before minimization)
        start_pdb_path = os.path.join(mol_output_dir, "start.pdb")
        
        with open(start_pdb_path, "w") as f:
            app.PDBFile.writeFile(topology, positions, f)
        
        print(f"[Mol {mol_idx} | Rep {rep}] Wrote start structure: {start_pdb_path}")



        if args.solvent in ["none", "vacuum"]:
            system = forcefield.createSystem(
                topology,
                nonbondedMethod=app.NoCutoff
            )
        else:
            system = forcefield.createSystem(
                topology,
                nonbondedMethod=app.PME,
                nonbondedCutoff=1.0 * unit.nanometer,
                constraints=app.HBonds
            )

            barostat = mm.MonteCarloBarostat(
                pressure,
                temperature,
                25
            )
            system.addForce(barostat)

        system.addForce(mm.CMMotionRemover())

        integrator = mm.LangevinIntegrator(
            temperature,
            1.0 / unit.picosecond,
            timestep
        )

        platform = mm.Platform.getPlatformByName("CUDA")
        platform.setPropertyDefaultValue("Precision", "mixed")

        simulation = app.Simulation(
            topology,
            system,
            integrator,
            platform
        )

        simulation.context.setPositions(positions)

        print(f"[Mol {mol_idx} | Rep {rep}] Minimizing")
        simulation.minimizeEnergy()

        simulation.reporters.append(
            app.DCDReporter(f"{mol_output_dir}/trajectory.dcd", 500)
        )

        simulation.reporters.append(
            app.StateDataReporter(
                f"{mol_output_dir}/log.txt",
                500,
                step=True,
                time=True,
                temperature=True,
                potentialEnergy=True,
                totalEnergy=True,
                volume=True
            )
        )

        simulation.step(steps)

        delta_t = dt.datetime.now() - time0
        print(f"[Mol {mol_idx} | Rep {rep}] Done in {delta_t.total_seconds():.2f}s")

    except Exception as e:
        print(f"❌ Failed mol {mol_idx}, rep {rep}: {e}")


if __name__ == "__main__":
    tasks = []

    for mol_idx in range(start_id, end_id):
        print(f"starting on molecule {mol_idx}")
        for rep in range(start_rep, end_rep+1):
            tasks.append((mol_idx, rep))

    n_parallel = 6

    with Pool(n_parallel) as p:
        p.map(run_simulation, tasks)
