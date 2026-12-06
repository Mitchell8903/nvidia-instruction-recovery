// task: Evaporate pheromone matrix for selected edges only (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pheromones[long long]: pointer to the pheromone matrix
// bounds: 0 <= edge_index < num_edges, 0 <= i, j < matrix_size
// launch: (num_edges + blockDim.x - 1) / blockDim.x

__device__ float evaporate(float pheromone, float evaporation_rate) {
    return max(pheromone * evaporation_rate, 0.0f);
}

extern "C" __global__ void kernel_entry(
    float* pheromones,
    long long num_edges,
    long long matrix_size,
    float evaporation_rate
) {
    long long edge_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge_index >= num_edges) return;

    // Assuming the pheromone matrix is stored as a flat array in row-major order
    for (long long i = 0; i < matrix_size; ++i) {
        for (long long j = 0; j <= i; ++j) {
            long long idx1 = i * matrix_size + j;
            long long idx2 = j * matrix_size + i;
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
            pheromones[idx1] = evaporate(pheromones[idx1], evaporation_rate);
            pheromones[idx2] = evaporate(pheromones[idx2], evaporation_rate);
        }
    }
}
