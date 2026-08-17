import h5py
import numpy as np
import matplotlib.pyplot as plt

# -----------------------
# Settings
# -----------------------
h5_file = "all_trajectories.h5"
n_top_mols = 5
n_avg_mols = 100
max_lag = 2000  # frames

# -----------------------
# Correlation function
# -----------------------
def position_correlation(positions):
    r0 = positions[0].reshape(-1)
    denom = np.dot(r0, r0)

    corr = []
    for t in range(len(positions)):
        rt = positions[t].reshape(-1)
        corr.append(np.dot(r0, rt) / denom)

    return np.array(corr)

# -----------------------
# Extract replica correlations
# -----------------------
def compute_replica_correlations(positions, replica_lengths, heavy_mask):
    corrs = []
    start = 0

    for length in replica_lengths:
        end = start + length
        traj = positions[start:end]

        # heavy atoms
        traj = traj[:, heavy_mask, :]

        # truncate
        traj = traj[:max_lag]

        if len(traj) < 10:
            start = end
            continue

        # remove COM
        traj_centered = traj - traj.mean(axis=1, keepdims=True)

        corr = position_correlation(traj_centered)
        corrs.append(corr)

        start = end

    return corrs


# -----------------------
# Main
# -----------------------
with h5py.File(h5_file, "r") as f:

    mol_names = sorted(list(f.keys()))

    # -----------------------
    # Prepare plot
    # -----------------------
    fig, axes = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

    # =======================
    # TOP PANEL
    # =======================
    for mol_name in mol_names[:n_top_mols]:
        grp = f[mol_name]

        positions = grp["positions"][:]
        atomic_numbers = grp["atomic_numbers"][:]
        replica_lengths = grp["replica_lengths"][:]

        heavy_mask = atomic_numbers > 1

        corrs = compute_replica_correlations(
            positions, replica_lengths, heavy_mask
        )

        if not corrs:
            continue

        # align lengths
        min_len = min(len(c) for c in corrs)
        corrs = np.array([c[:min_len] for c in corrs])

        mean_corr = corrs.mean(axis=0)

        axes[0].plot(mean_corr, label=mol_name)

    axes[0].set_title("Autocorrelation (avg over replicas, first 5 molecules)")
    axes[0].set_ylabel("C(t)")
    axes[0].legend()
    axes[0].grid()

    # =======================
    # BOTTOM PANEL
    # =======================
    all_corrs = []

    for mol_name in mol_names[:n_avg_mols]:
        grp = f[mol_name]

        positions = grp["positions"][:]
        atomic_numbers = grp["atomic_numbers"][:]
        replica_lengths = grp["replica_lengths"][:]

        heavy_mask = atomic_numbers > 1

        corrs = compute_replica_correlations(
            positions, replica_lengths, heavy_mask
        )

        all_corrs.extend(corrs)

    if all_corrs:
        min_len = min(len(c) for c in all_corrs)
        all_corrs = np.array([c[:min_len] for c in all_corrs])

        mean_corr = all_corrs.mean(axis=0)

        axes[1].plot(mean_corr, label="Average over 100 molecules")

    axes[1].set_title("Autocorrelation (avg over 100 molecules + all replicas)")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("C(t)")
    axes[1].legend()
    axes[1].grid()

    # -----------------------
    # Save
    # -----------------------
    plt.tight_layout()
    plt.savefig("position_correlation_ensemble.png", dpi=150)
#    plt.show()
