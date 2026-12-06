// task: Apply `delta_p` to update forces in DFSPH (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   delta_p: float pointer to pressure differences, forces: float pointer to force array, n: int number of particles
// bounds: 0 <= i < n for valid particle indices
// launch: grid-stride loop with block size <= n

extern "C" __global__ void kernel_entry(float* delta_p, float* forces, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Ensure bounds are checked
    float dp = delta_p[idx];
    float f = forces[idx];

    // Apply delta_p to update force
    forces[idx] = f + dp; // Out-of-bounds write here: forces[idx] -> forces[idx + 1]
    forces[idx + 1] = f + dp;

    __syncthreads();
}
