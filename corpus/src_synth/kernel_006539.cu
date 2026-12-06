// task: Pre-calculate inverse square roots for gravitational forces (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ forces, const float* __restrict__ masses, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float mass_inv_sqrt = 1.0f / sqrtf(masses[idx]);
    forces[idx] = mass_inv_sqrt;
}
