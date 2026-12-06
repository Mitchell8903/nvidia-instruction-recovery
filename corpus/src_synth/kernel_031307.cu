// task: Calculate interfacial tension for fluid phases (double, from EOS/correlations)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_tension: output array for interfacial tensions [n_phases*n_phases]
//         d_density1: input array for density of phase 1 [n_phases]
//         d_density2: input array for density of phase 2 [n_phases]
// bounds: n_phases > 0
// launch: grid_size = ceil(n_phases / blockDim.x), block_size = blockDim.x

__device__ double calculateTension(double rho1, double rho2) {
    // Example tension calculation using the square root of densities
    return sqrt(rho1 * rho2);
}

extern "C" __global__ void kernel_entry(double* d_tension, const double* d_density1, const double* d_density2, int n_phases) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_phases) return;

    // Bounds check
    if (idx < n_phases) {
        double tension = calculateTension(d_density1[idx], d_density2[idx]);
        d_tension[idx] = tension;  // Remove __syncthreads()
    }
}
