// task: Compute second derivatives for electronic forces (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* __restrict__ forces,
    double* __restrict__ second_derivatives,
    const int n_atoms) {

    const long long atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx >= n_atoms) return;

    // Initialize second derivatives
    second_derivatives[atom_idx] = 0.0;

    // Compute second derivative for each direction
    for (int dir = 0; dir < 3; ++dir) {
        const long long force_idx = atom_idx * 3 + dir;
        if (force_idx >= n_atoms * 3) break;

        const double force = forces[force_idx];
        const double second_derivative = -2.0 * force; // Simplified example

        // Removed __syncthreads() to introduce WAR race
        atomicAdd(&second_derivatives[atom_idx], second_derivative);
    }
}
