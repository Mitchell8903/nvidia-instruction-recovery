// task: Generate normal float numbers (Box-Muller) using __shfl_up_sync for state passing.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: pointer to input data, y: pointer to output data, n: number of elements
// bounds: x and y are valid pointers, n is non-negative
// launch: grid size * block size must be >= n

__device__ float box_muller(float u1, float u2) {
    float r = sqrt(-2.0f * log(u1));
    float theta = 2.0f * M_PI * u2;
    return r * cos(theta);
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    // Ensure indices are within bounds
    if (2 * tid >= n) return;

    // Shift read index by +1 to introduce oob_read
    float u1 = __shfl_sync(0xFFFFFFFF, x[tid], 0);
    float u2 = __shfl_sync(0xFFFFFFFF, x[tid + 1], 2); // Change from 1 to 2

    // Compute normal number and store in output
    y[tid] = box_muller(u1, u2);
}
