// task: Form initial guess for density matrix (double, superposition of atomic densities).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *rho, double *atomic_rho, int num_atoms, long long total_grid_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_grid_points) return;

    rho[idx] = 0.0;
    for (int i = 0; i < num_atoms; ++i) {
        if (idx == static_cast<long long>(atomic_rho[i])) {
            rho[idx] = 1.0 / static_cast<double>(num_atoms);
            break;
        }
    }

    __syncthreads();
}
