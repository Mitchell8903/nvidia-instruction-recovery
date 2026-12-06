// task: Calculate the gradient of a one-electron operator matrix element with respect to nuclear coordinates, double.
// injection_type: safe

#include <cuda_runtime.h>

// args:   op_value: double* - Output array for gradients
//         n_electrons: int - Number of electrons
//         n_nuclei: int - Number of nuclei
//         electron_positions: double* - Positions of the electrons
//         nucleus_positions: double* - Positions of the nuclei
//         nuclear_charges: double* - Charges of the nuclei
// bounds: n_electrons > 0, n_nuclei > 0
// launch: threads_per_block = (n_electrons * n_nuclei) / warpsize, blocks_per_grid = ceil(n_electrons * n_nuclei / threads_per_block)
extern "C" __global__ void kernel_entry(double* op_value, int n_electrons, int n_nuclei, const double* electron_positions, const double* nucleus_positions, const double* nuclear_charges) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_electrons * n_nuclei) return;

    int electron_idx = idx / n_nuclei;
    int nucleus_idx = idx % n_nuclei;

    const double* electron_pos = &electron_positions[electron_idx * 3];
    const double* nucleus_pos = &nucleus_positions[nucleus_idx * 3];
    double charge = nuclear_charges[nucleus_idx];

    double dx = electron_pos[0] - nucleus_pos[0];
    double dy = electron_pos[1] - nucleus_pos[1];
    double dz = electron_pos[2] - nucleus_pos[2];
    double distance = sqrt(dx * dx + dy * dy + dz * dz);

    if (distance == 0.0) {
        op_value[idx] = 0.0;
        return;
    }

    double gradient_factor = charge / (distance * distance * distance);
    op_value[idx * 3] = gradient_factor * dx;
    op_value[idx * 3 + 1] = gradient_factor * dy;
    op_value[idx * 3 + 2] = gradient_factor * dz;
}
