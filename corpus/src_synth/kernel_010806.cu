// task: Generate correlated multi-asset paths (float, N assets, Cholesky from L2 cache)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* paths, const float* L, int numPaths, int numAssets) {
    __shared__ float L_shared[256]; // Shared memory for Cholesky decomposition

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int assetIdx = threadIdx.y;

    if (idx >= numPaths || assetIdx >= numAssets) return;

    float* path = paths + idx * numAssets;

    // Copy L to shared memory
    L_shared[threadIdx.x] = L[assetIdx];
    __syncthreads();

    // Compute correlated multi-asset paths
    for (int i = 0; i < assetIdx; ++i) {
        float sum = 0.0f;
        for (int j = 0; j <= i; ++j) {
            sum += L_shared[j] * path[i];
        }
        path[assetIdx] -= sum;
    }

    // Remove the following __syncthreads()
    // __syncthreads();

    if (assetIdx > 0) {
        float correlatedValue = 0.0f;
        for (int i = 0; i < assetIdx; ++i) {
            correlatedValue += L_shared[i] * path[i];
        }
        path[assetIdx] += correlatedValue;
    }

    // Remove the following __syncthreads()
    // __syncthreads();
}
