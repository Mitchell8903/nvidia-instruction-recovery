// task: MMAS pheromone update: deposit only on best-of-iteration path (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pheromone_map - pointer to the pheromone map array
// bounds: pheromone_map is of size (num_rows x num_cols)
// launch: gridDim.x * blockDim.x should equal num_rows, and gridDim.y * blockDim.y should equal num_cols
extern "C" __global__ void kernel_entry(float* pheromone_map, int num_rows, int num_cols) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    const long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= num_rows || col >= num_cols) {
        return;
    }

    // Assuming best_of_iteration_path is an array of indices where the path is stored
    int* best_of_iteration_path;  // This should be passed as a global variable or through other means
    extern __shared__ int shared_path[];

    if (threadIdx.x < num_cols) {
        shared_path[threadIdx.x] = best_of_iteration_path[row * num_cols + threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x == col) {
        pheromone_map[row * num_cols + col] += 1.0f;
    }

    __syncthreads();
    if (threadIdx.x < num_rows) {  // Introduce barrier divergence
        __syncthreads();           // Barrier inside conditional branch
    }
}
