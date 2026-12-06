// task: Initialize pheromone matrix in shared memory block to uniform value (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N - size of the square pheromone matrix, P - initial pheromone value
// bounds: N > 0
// launch: grid-stride loop

__device__ void initialize_pheromones(float* shared_matrix, int N, float P) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N * N) {
        int row = idx / N;
        int col = idx % N;
        if (threadIdx.x < N) {  // Introduce barrier divergence
            shared_matrix[row * N + col] = P;
            __syncthreads();  // Barrier inside branch that not all threads take
        }
    }
}

extern "C" __global__ void kernel_entry(float* shared_matrix, int N, float P) {
    initialize_pheromones(shared_matrix, N, P);
}
