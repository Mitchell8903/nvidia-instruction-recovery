// task: Compute `float` dot product of two particle velocity vectors.
// injection_type: safe

#include <cuda_runtime.h>

// args:   vel1: pointer to first velocity vector
//         vel2: pointer to second velocity vector
//         result: output dot product
// bounds: Assumes both vel1 and vel2 are of length 3 and accessible in global memory.
// launch: Launch with block size 1x1x1 and grid size 1x1x1 or larger.

extern "C" __global__ void kernel_entry(float *vel1, float *vel2, float *result) {
    int idx = threadIdx.x;
    if (idx >= 3) return;

    // Load data
    __shared__ float s_vel1[3];
    __shared__ float s_vel2[3];
    s_vel1[idx] = vel1[idx];
    s_vel2[idx] = vel2[idx];

    __syncthreads();

    // Compute dot product
    extern __shared__ float dot_product[];
    if (idx == 0) {
        dot_product[0] = 0.0f;
    }
    __syncthreads();

    dot_product[idx] = s_vel1[idx] * s_vel2[idx];
    __syncthreads();

    // Reduce to a single value
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            dot_product[idx] += dot_product[idx + s];
        }
        __syncthreads();
    }

    __syncthreads();

    // Write result
    if (idx == 0) {
        *result = dot_product[0];
    }
}
