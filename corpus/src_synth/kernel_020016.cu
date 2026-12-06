// task: Apply a constraint to a specific bond (double, iterative L-BFGS update).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p_new - updated positions [float*], n_atoms - number of atoms [int], bond_index - index of the bond to constrain [int], constraint_value - target distance for the bond [double]
// bounds: n_atoms > 0, bond_index is a valid index into positions
// launch: blockDim.x >= 1, gridDim.x * blockDim.x >= n_atoms

extern "C" __global__ void kernel_entry(float* p_new, int n_atoms, int bond_index, double constraint_value) {
    const int atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx < n_atoms) {
        // Calculate the indices of the atoms forming the bond
        int idx1 = (bond_index % 2 == 0) ? bond_index : bond_index - 1;
        int idx2 = (bond_index % 2 == 0) ? bond_index + 1 : bond_index;

        if (atom_idx == idx1 || atom_idx == idx2) {
            // Calculate the current distance between the atoms
            float dx = p_new[3 * idx1] - p_new[3 * idx2]; // OOB READ: idx2 could be out of bounds
            float dy = p_new[3 * idx1 + 1] - p_new[3 * idx2 + 1];
            float dz = p_new[3 * idx1 + 2] - p_new[3 * idx2 + 2];
            double current_distance = sqrt(dx * dx + dy * dy + dz * dz);

            // Calculate the constraint
            if (current_distance != 0.0) {
                double scale_factor = constraint_value / current_distance;
                if (atom_idx == idx1) {
                    p_new[3 * atom_idx] -= scale_factor * dx;
                    p_new[3 * atom_idx + 1] -= scale_factor * dy;
                    p_new[3 * atom_idx + 2] -= scale_factor * dz;
                } else {
                    p_new[3 * atom_idx] += scale_factor * dx;
                    p_new[3 * atom_idx + 1] += scale_factor * dy;
                    p_new[3 * atom_idx + 2] += scale_factor * dz;
                }
            }
        }
    }
}
