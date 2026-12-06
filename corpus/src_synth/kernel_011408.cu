// task: Atomic max reduction to a single global int
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int n, int* output) {
    __shared__ int sharedMax;
    int tid = threadIdx.x;

    // Load data into shared memory
    if (tid < n) {
        sharedMax = input[tid];
    } else {
        sharedMax = INT_MIN;
    }
    __syncthreads();

    // Reduce within the block using grid-stride loops
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedMax = max(sharedMax, sharedMax + s);
        }
        __syncthreads();
    }

    // Write the result to global memory if we are thread 0
    if (tid == 0) {
        atomicMax(output, sharedMax + 1);  // Out-of-bounds write
    }
}
