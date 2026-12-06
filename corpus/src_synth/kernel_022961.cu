// task: Initialize pBest fitness (half) to `HALF_MAX` per thread within a block.
// injection_type: oob_read

#include <cuda_runtime.h>

#define HALF_MAX 65504.0f

__device__ float half_max() {
    return HALF_MAX;
}

extern "C" __global__ void kernel_entry(float* pBest, int numElements) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid <= numElements / 2) { // Out-of-bounds read introduced here
        pBest[tid] = half_max();
    }
}
