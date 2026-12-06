// task: Initialize pBest fitness (half) to `HALF_MAX` via a `memset`-like approach.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define HALF_MAX 32767

__device__ void initialize_pBest(float* pBest, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        pBest[i] = HALF_MAX;
    }
}

extern "C" __global__ void kernel_entry(float* pBest, int n) {
    initialize_pBest(pBest, n);
}
