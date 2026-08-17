#!/usr/bin/env python

import os
import numpy as np

from rdkit import Chem
from rdkit.Chem import AllChem

import openmm as mm
import openmm.app as app
from openmm import unit

#from openmmforcefields.generators import GAFFTemplateGenerator
from openmmforcefields.generators import SMIRNOFFTemplateGenerator
from openff.toolkit.topology import Molecule
from openff.toolkit.typing.engines.smirnoff import ForceField


import argparse
import datetime as dt
import logging
logging.getLogger("openff").setLevel(logging.DEBUG)
logging.getLogger("openff.toolkit").setLevel(logging.DEBUG)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
time0 = dt.datetime.now()

# -----------------------
# Settings
# -----------------------
parser = argparse.ArgumentParser()
parser.add_argument("--solvent", type=str, choices=["none", "vacuum", "tip4p", "tip3p"], default="none", help="Choose the solvation environment for this simulation")
parser.add_argument("--output", type=str, default="output", help="Choose a directory into which to write the output")
parser.add_argument("--simtime", type=int, default=1, help="Choose the simulation time in nanoseconds")
parser.add_argument("--system-xml", type=str, help="Precomputed system XML file")
parser.add_argument("--topology-pdb", type=str, help="Topology PDB file corresponding to system")
parser.add_argument("--positions-npy", type=str, help="Positions numpy file (nanometers)")
parser.add_argument("--boxsize", type=float, default=6, help="Size of the cubic simulation box in nm")
parser.add_argument("--device", type=int, default=0)
args = parser.parse_args()


input_file = "protac.sdf"
output_dir = args.output
system_xml = f"{output_dir}/system.xml"
topology_pdb = f"{output_dir}/topology.pdb"
positions_file = f"{output_dir}/positions.npy"
log_txt = f"{output_dir}/log.txt"
print(f"logging to {log_txt}")

temperature = 300 * unit.kelvin
timestep = 2 * unit.femtoseconds
simulation_time = args.simtime * unit.nanoseconds

steps = int(simulation_time / timestep)

box_size_nm = args.boxsize

# process arguments

print("================================")
print("DETECTED PARAMETERS:")
print(f"Input file: {input_file}")
print(f"Output diretory: {output_dir}")
print(f"Solvent: {args.solvent}")
print(f"Temperature: {temperature}")
print(f"Time step: {timestep}")
print(f"Simulation length: {simulation_time}")
print(f"Box size: {box_size_nm} nm")

# -----------------------
# If parameters exist, load them
# -----------------------
os.makedirs(output_dir, exist_ok=True)

if args.system_xml and args.topology_pdb and args.positions_npy:
    # -----------------------
    # Load precomputed system
    # -----------------------
    print("Loading precomputed system...")
    with open(args.system_xml) as f:
        system = mm.XmlSerializer.deserialize(f.read())
    pdb = app.PDBFile(args.topology_pdb)
    topology = pdb.topology
    positions = np.load(args.positions_npy) * unit.nanometer
else:
    
    print("Reading molecule")
    
    supplier = Chem.SDMolSupplier(input_file, removeHs=False)
    mol = supplier[0]
    
    if mol is None:
        raise RuntimeError("Failed to read molecule")
    
    # add hydrogens
    mol = Chem.AddHs(mol)
    
    print("Optimising geometry")
    
    if mol.GetNumConformers() == 0:
        AllChem.EmbedMolecule(mol)
    
    AllChem.MMFFOptimizeMolecule(mol)
    
    delta_t = dt.datetime.now() - time0
    print(f"Molecule read after {delta_t.total_seconds()} seconds")
    print(f"That is {delta_t.total_seconds()/60:.2f} minutes")
    
    # -----------------------
    # Convert molecule to OpenFF
    # -----------------------
    
    off_mol = Molecule.from_rdkit(mol)
    topology = off_mol.to_topology().to_openmm()
    positions = off_mol.conformers[0].to_openmm()
        
    
    # -----------------------
    # Create modeller
    # -----------------------
    
    modeller = app.Modeller(topology, positions)
    
    # periodic box
    box_vectors = (
        mm.Vec3(box_size_nm,0,0),
        mm.Vec3(0,box_size_nm,0),
        mm.Vec3(0,0,box_size_nm)
    ) * unit.nanometer
    
    modeller.topology.setPeriodicBoxVectors(box_vectors)
    
    # -----------------------
    # Load OpenMM force field
    # -----------------------
    
    if args.solvent == "none":
    
        print("Running in vacuum")
    
        forcefield = app.ForceField()
    
    elif args.solvent == "tip3p":
    
        print("Using TIP3P water")
    
        forcefield = app.ForceField(
            "amber14/tip3p.xml"
        )
    
    elif args.solvent == "tip4p":
    
        print("Using TIP4P water")
    
        forcefield = app.ForceField(
            "amber14/tip4pew.xml"
        )
    
    # -----------------------
    # Register OpenFF ligand
    # -----------------------
    print("Computing mmff charges") 
    #off_mol.assign_partial_charges("am1bcc")  # or "mmff" if using vacuum
    off_mol.assign_partial_charges("mmff94")  # or "mmff" if using vacuum
    print("Computed mmff charges") 
    smirnoff = SMIRNOFFTemplateGenerator(
        molecules=[off_mol],
        forcefield="openff-2.1.0"
    )
    
    forcefield.registerTemplateGenerator(smirnoff.generator)
    
    
    # -----------------------
    # Add solvent if needed
    # -----------------------
    
    if args.solvent == "tip3p":
    
        modeller.addSolvent(
            forcefield,
            model="tip3p",
            boxSize=mm.Vec3(box_size_nm, box_size_nm, box_size_nm)*unit.nanometer
        )
    
    elif args.solvent == "tip4p":
    
        modeller.addSolvent(
            forcefield,
            model="tip4pew",
            boxSize=mm.Vec3(box_size_nm, box_size_nm, box_size_nm)*unit.nanometer
        )
    
    # update topology
    topology = modeller.topology
    positions = modeller.positions
    
    # -----------------------
    # Create system
    # -----------------------
    
    print("Creating OpenMM system")
    
    if args.solvent == "none" or args.solvent == "vacuum":
        print("Creating molecule without solvent") 
        system = forcefield.createSystem(
            topology,
            nonbondedMethod=app.NoCutoff
        )
        print("Molecule is ready") 
    
    else:
    
        system = forcefield.createSystem(
            topology,
            nonbondedMethod=app.PME,
            nonbondedCutoff=1.0*unit.nanometer,
            constraints=app.HBonds
        )
    
    system.addForce(mm.CMMotionRemover())
   
    with open(system_xml, "w") as f:
        f.write(mm.XmlSerializer.serialize(system))
    
    with open(topology_pdb, "w") as f:
        app.PDBFile.writeFile(topology, positions, f)
    
    np.save(positions_file, positions.value_in_unit(unit.nanometer))

    delta_t = dt.datetime.now() - time0
    print(f"System created after {delta_t.total_seconds()} seconds")
    print(f"That is {delta_t.total_seconds()/60:.2f} minutes")

# -----------------------
# Integrator
# -----------------------

integrator = mm.LangevinIntegrator(
    temperature,
    1.0/unit.picosecond,
    timestep
)

platform = mm.Platform.getPlatformByName("CUDA")

platform.setPropertyDefaultValue("DeviceIndex", str(args.device))
platform.setPropertyDefaultValue("Precision", "mixed")
platform.setPropertyDefaultValue("DeterministicForces", "false")

simulation = app.Simulation(
    topology,
    system,
    integrator,
    platform
)

simulation.context.setPositions(positions)

#==============================
# ENERGY MINIMIZATION
#==============================
print("Minimizing energy")

simulation.minimizeEnergy()

delta_t = dt.datetime.now() - time0
print(f"Energy minimised after {delta_t.total_seconds()} seconds")
print(f"That is {delta_t.total_seconds()/60:.2f} minutes")

#==============================
# MAIN RUN 
#==============================
simulation.reporters.append(app.DCDReporter(f"{output_dir}/trajectory.dcd", 500))

simulation.reporters.append(app.StateDataReporter(
    "log.txt",
    1000,
    step=True,
    time=True,
    temperature=True,
    potentialEnergy=True,
    kineticEnergy=True,
    totalEnergy=True,
    volume=True,
    density=True,
    speed=True,
    progress=True,
    remainingTime=True,
    totalSteps=steps,
    separator="\t"
))


simulation.reporters.append(
    app.CheckpointReporter(f"{output_dir}/checkpoint.chk", 25000)
)

print("Running simulation")

simulation.step(steps)

delta_t = dt.datetime.now() - time0
print(f"Simulation finished after {delta_t.total_seconds()} seconds")
print(f"That is {delta_t.total_seconds()/60:.2f} minutes")
