// task: PageRank iteration using shared memory for neighbor scores (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   urlCount: int, currentScores: float*, newScores: float*, neighbors: int**, neighborCounts: int*
// bounds: urlCount > 0, each url has at least one outgoing link
// launch: blockDim.x == urlCount

extern "C" __global__ void kernel_entry(int urlCount, float* currentScores, float* newScores, int** neighbors, int* neighborCounts) {
    int idx = blockIdx.x;

    // Shared memory for neighbor scores
    extern __shared__ float neighborScoreSum[];

    // Initialize shared memory
    if (threadIdx.x < urlCount) {
        neighborScoreSum[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int startIndex = idx * neighborCounts[idx];
    int endIndex = startIndex + neighborCounts[idx];

    float scoreToDistribute = currentScores[idx] / neighborCounts[idx];

    // Compute sum of neighbor scores in shared memory
    for (int i = startIndex; i < endIndex; ++i) {
        neighborScoreSum[neighbors[idx][i]] = scoreToDistribute;  // Injected WAW race here
    }

    __syncthreads();

    // Write result to global memory
    newScores[idx] = neighborScoreSum[threadIdx.x];
}
