// task: Initialize pBest positions (float) using current positions, fetching from global memory with `__ldg`.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pBest (float*), positions (const float*), numParticles (int)
// bounds: numParticles > 0
// launch: gridDim.x * blockDim.x >= numParticles

__device__ float fetch_with_ldg(const float* array, long long index) {
    return __ldg(array + index);
}

extern "C" __global__ void kernel_entry(float* pBest, const float* positions, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(numParticles)) {
        // Remove the __syncthreads() to create a WAR data race
        pBest[idx] = fetch_with_ldg(positions, idx);
    }
}
