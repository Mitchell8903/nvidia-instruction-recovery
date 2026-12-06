// task: Update particle `m/rho` values for efficiency (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   m: mass values, r: radius values, rho: density array to be updated
// bounds: m and r arrays are at least size n, rho is at least size n
// launch: one block per particle with blockDim.x = 1

extern "C" __global__ void kernel_entry(float* m, float* r, float* rho, int n) {
    const long long idx = blockIdx.x;
    if (idx >= n) return;

    float mass = m[idx];
    float radius = r[idx];

    // Ensure no division by zero
    if (radius == 0.0f) {
        rho[idx] = 0.0f; // or handle as needed
        return;
    }

    float density = mass / radius;
    rho[idx] = density;

    __syncthreads();
}
