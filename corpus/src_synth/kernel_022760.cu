// task: Initialize gBest position (double) by copying first pBest from a specific block.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* gBest, double* pBest, int blockIndex) {
    // Ensure bounds check for global memory access
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index == 0) { // Only thread in the block writes to gBest
        gBest[blockIndex] = pBest[blockIndex];
    }
}
