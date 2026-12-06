// task: Calculate fitness of int chromosomes by checking adjacency in a graph.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   chrom: input chromosome of integers, adjMat: adjacency matrix, fitOut: output fitness values
// bounds: chrom has size N, adjMat is N x N symmetric with 0s on diagonal and 1s for edges, fitOut has size N
// launch: gridDim.x * blockDim.x >= N

__device__ float calculateFitness(const int* chrom, const int* adjMat, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return 0.0f;

    float fitness = 1.0f;
    for (int i = 0; i < N; ++i) {
        if (adjMat[idx * N + i] == 1 && chrom[i] != chrom[idx]) {
            fitness *= 0.5f;
        }
    }
    return fitness;
}

extern "C" __global__ void kernel_entry(const int* chrom, const int* adjMat, float* fitOut, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float fitness = calculateFitness(chrom, adjMat, N);
    // Remove the synchronization barrier to introduce WAR race
    __syncthreads();
    fitOut[idx] = fitness;
}
