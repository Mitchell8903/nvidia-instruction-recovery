// task: Initialize pBest fitness values (float) to positive infinity.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float positiveInfinity() {
    return 1.0f / 0.0f;
}

extern "C" __global__ void kernel_entry(float* pBest, int populationSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(populationSize)) { // Vulnerable line
        pBest[idx] = positiveInfinity();
    }
}
