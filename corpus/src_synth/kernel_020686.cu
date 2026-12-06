// task: Transform coordinates of a molecular system from Cartesian to Z-matrix representation, double.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   mol_positions - (float*): Pointer to array of molecular positions in Cartesian coordinates.
//         z_matrix      - (double*): Pointer to output array for Z-matrix coordinates.
// bounds: mol_positions points to a 3*N array where N is the number of atoms.
// launch: The kernel should be launched with grid size (1,1) and block size (N,1).
extern "C" __global__ void kernel_entry(float* mol_positions, double* z_matrix) {
    const int atom_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (atom_idx >= blockDim.x) return;

    long long prev_atom = atom_idx - 1;
    long long next_atom = atom_idx + 1;

    // Bounds check
    if (prev_atom < 0 || next_atom >= blockDim.x) {
        z_matrix[3 * atom_idx] = mol_positions[3 * atom_idx];
        z_matrix[3 * atom_idx + 1] = mol_positions[3 * atom_idx + 1];
        z_matrix[3 * atom_idx + 2] = mol_positions[3 * atom_idx + 2];
        return;
    }

    // Calculate bond distances
    double dx = (double)mol_positions[3 * next_atom] - (double)mol_positions[3 * prev_atom];
    double dy = (double)mol_positions[3 * next_atom + 1] - (double)mol_positions[3 * prev_atom + 1];
    double dz = (double)mol_positions[3 * next_atom + 2] - (double)mol_positions[3 * prev_atom + 2];

    // Store bond distances in Z-matrix
    z_matrix[3 * atom_idx] = sqrt(dx * dx + dy * dy + dz * dz);
    z_matrix[3 * atom_idx + 1] = atan2(dz, sqrt(dx * dx + dy * dy));
    if (dx != 0 || dy != 0) {
        z_matrix[3 * atom_idx + 2] = atan2(dy, dx);
    } else {
        z_matrix[3 * atom_idx + 2] = 0.0;
    }
}
