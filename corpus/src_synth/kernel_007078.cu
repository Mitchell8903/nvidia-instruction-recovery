// task: Calculate potential energy for a simple harmonic bond (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   k - spring constant, r0 - equilibrium length, x - current distance between particles
// bounds: 1 <= gridDim.x * blockDim.x, 1 <= r0
// launch: one thread per bond

__device__ double calculate_potential(double k, double r0, double x) {
    if (x < 0.0) x = -x; // Ensure distance is non-negative
    return 0.5 * k * (x - r0) * (x - r0);
}

extern "C" __global__ void kernel_entry(double* potential, const double* k, const double* r0, const double* x, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double p = calculate_potential(k[idx], r0[idx], x[idx]);
    potential[idx] = p; // Introduce out-of-bounds write here
}
