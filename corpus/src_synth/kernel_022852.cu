// task: Reduce gBest position (half) using a block-level reduction that then writes to a global reduction buffer.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* gBest, int* reductionBuffer, int numElements) {
    // Local reduction buffer
    __shared__ int sReduction[256];

    // Load data into shared memory
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numElements / 2) {
        sReduction[tid] = gBest[idx];
    } else {
        sReduction[tid] = INT_MAX; // Initialize to maximum for reduction
    }
    __syncthreads();

    // Block-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sReduction[tid] = min(sReduction[tid], sReduction[tid + s]);
        }
        __syncthreads();
    }

    // Write result to global reduction buffer
    if (tid == 0) {
        reductionBuffer[blockIdx.x] = sReduction[0];
    }
}
