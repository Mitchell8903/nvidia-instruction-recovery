// task: Initialize pBest fitness values (half) to `HALF_MAX` in a coalesced manner.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pBest: pointer to shared memory where pBest values are stored, halfMax: maximum value for half data type
// bounds: pBest is a valid pointer to shared memory with at least blockDim.x elements
// launch: blockDim.x must be a power of 2

extern "C" __global__ void kernel_entry(float* pBest, float halfMax) {
    int idx = threadIdx.x;
    if (idx < blockDim.x) {
        // Removed __syncthreads() here
        pBest[idx] = halfMax;
        __syncthreads(); // Moved syncthreads() here instead
    }
}
