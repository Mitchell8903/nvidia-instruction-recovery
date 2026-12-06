// task: BFS single-source reachability (bool visited array)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define BREADTH 32

__device__ void bfs_step(char* visited, char* queue, int queue_size, int grid_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= queue_size) return;

    __shared__ char shared_queue[BREADTH];
    __syncthreads();

    shared_queue[threadIdx.x] = queue[idx];
    // Missing __syncthreads() here

    for (int i = 0; i < grid_dim; ++i) {
        long long offset = static_cast<long long>(i) * grid_dim + static_cast<long long>(shared_queue[threadIdx.x]);
        if (offset >= static_cast<long long>(grid_dim) * grid_dim) continue;

        if (!visited[offset]) {
            visited[offset] = 1;
            queue[atomicAdd(&queue_size, 1)] = i * grid_dim + static_cast<int>(offset % grid_dim);
        }
    }

    __syncthreads();
}

extern "C" __global__ void kernel_entry(char* visited, char* queue, int queue_size, int grid_dim) {
    bfs_step(visited, queue, queue_size, grid_dim);
}
