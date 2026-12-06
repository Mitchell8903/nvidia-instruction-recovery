// task: Evaluate fitness of int chromosomes for a max-clique problem with shared memory graph representation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

extern "C" __global__ void kernel_entry(int* chromosome, int* adjacency_matrix, int n, float* fitness_scores) {
    __shared__ int shared_adjacency[BLOCK_SIZE][BLOCK_SIZE];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Load adjacency matrix into shared memory
    if (row < n && col < n) {
        shared_adjacency[threadIdx.y][threadIdx.x] = adjacency_matrix[row * n + col];
    }
    __syncthreads();

    float fitness = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (chromosome[i] == 1) { // Node is part of the clique
            for (int j = 0; j <= i; ++j) {
                if (shared_adjacency[threadIdx.y][threadIdx.x] & (1 << j)) {
                    fitness += chromosome[j];
                }
            }
        }
    }

    // Write fitness score to global memory
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        fitness_scores[idx] = fitness; // WAW data race here: multiple threads write to the same address
    }
}
