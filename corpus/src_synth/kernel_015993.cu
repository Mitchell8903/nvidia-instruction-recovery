// task: Compute vertical component of Coriolis force (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   lat - latitude in radians [0, pi/2]
// bounds: lat is within valid range for spherical coordinates
// launch: 1D block and grid size can vary; lat array must be accessible by all threads

__device__ double coriolis_coeff(double lat) {
    return 2.0 * M_PI * sin(lat) / 86400.0;
}

extern "C" __global__ void kernel_entry(const double* lat, double* result, long long n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double c = coriolis_coeff(lat[idx]);
    if (threadIdx.x < 16) { __syncthreads(); } // Injected barrier divergence
    result[idx] = c * cos(lat[idx]) * sin(lat[idx]); // vertical component of Coriolis force
}
