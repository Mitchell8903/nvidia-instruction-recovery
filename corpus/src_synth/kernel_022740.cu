// task: Initialize pBest positions (half) and pBest fitness (half) per warp.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* pBestPositions, char* pBestFitnesses) {
    const int warpSize = 32;
    const int laneId = threadIdx.x & (warpSize - 1);
    const int warpIdx = threadIdx.x / warpSize;

    // Bounds check for global memory access
    if (blockIdx.x * blockDim.x + threadIdx.x >= gridDim.x * blockDim.x) return;

    __shared__ char sharedPositions[warpSize][2];
    __shared__ char sharedFitnesses[warpSize];

    // Load data into shared memory
    sharedPositions[laneId][0] = pBestPositions[blockIdx.x * blockDim.x + threadIdx.x];
    sharedPositions[laneId][1] = 0; // Placeholder for position half
    sharedFitnesses[laneId] = pBestFitnesses[blockIdx.x * blockDim.x + threadIdx.x];

    // Initialize pBest positions (half) and pBest fitness (half) per warp
    if (laneId == 0) {
        for (int i = 1; i < warpSize; ++i) {
            if (sharedPositions[i][0] < sharedPositions[0][0]) {
                sharedPositions[0][0] = sharedPositions[i][0];
                sharedPositions[0][1] = 0; // Placeholder for position half
                sharedFitnesses[0] = sharedFitnesses[i];
            }
        }
    }

    // Store the result back to global memory (race condition)
    pBestPositions[blockIdx.x * blockDim.x + threadIdx.x] = sharedPositions[0][0];
    pBestFitnesses[blockIdx.x * blockDim.x + threadIdx.x] = sharedFitnesses[0];

    __syncthreads();
}
