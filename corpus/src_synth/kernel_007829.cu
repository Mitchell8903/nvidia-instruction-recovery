// task: Compute `double` precision pressure corrections for IISPH
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_pressures[] - input pressures to be corrected, double*
//         d_densities[] - densities corresponding to pressures, float*
//         d_correction_factors[] - output correction factors, double*
// bounds: N is the number of particles, must be known at runtime
// launch: gridSize = (N + 255) / 256, blockSize = 256

__device__ double compute_correction(double pressure, float density) {
    return pressure / (density * density);
}

extern "C" __global__ void kernel_entry(double* d_pressures, float* d_densities, double* d_correction_factors, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double pressure = d_pressures[idx];
    float density = d_densities[idx];

    if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence

    double correction_factor = compute_correction(pressure, density);

    d_correction_factors[idx] = correction_factor;

    if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence
}
