// task: Calculate bond force derivatives for Hessian construction (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   bonds (input): array of bond lengths
//         forces (output): array of bond force derivatives
// bounds: 0 <= i < num_bonds, 0 <= j < max_atoms_per_molecule
// launch: grid-stride loop over bonds

extern "C" __global__ void kernel_entry(double* bonds, double* forces, int num_bonds, int max_atoms_per_molecule) {
    long long bond_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (bond_idx >= num_bonds) return;

    // Example calculation: Hooke's law
    const double k = 100.0; // spring constant
    const double r0 = 1.0; // equilibrium length
    long long atom_i = bonds[bond_idx * 2];
    long long atom_j = bonds[bond_idx * 2 + 1];

    if (atom_i < 0 || atom_i >= max_atoms_per_molecule || atom_j < 0 || atom_j >= max_atoms_per_molecule) return;

    double r = bonds[bond_idx] - r0;
    double force = -k * r;

    // Write forces to output array
    forces[atom_i * max_atoms_per_molecule + bond_idx] += force / 2.0; // Removed __syncthreads()
    forces[atom_j * max_atoms_per_molecule + bond_idx] -= force / 2.0;
}
