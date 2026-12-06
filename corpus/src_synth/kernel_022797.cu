// task: Update pBest positions (float) based on current fitness, handling NaNs gracefully.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void safeUpdate(float& pBest, float fitness) {
    if (!isnan(fitness)) {
        pBest = fitness;
    }
}

extern "C" __global__ void kernel_entry(float* pBest, float* fitness, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    while (i < N) {
        safeUpdate(pBest[i], fitness[i]); // Missing __syncthreads()
        i += gridDim.x * blockDim.x;
    }
}
