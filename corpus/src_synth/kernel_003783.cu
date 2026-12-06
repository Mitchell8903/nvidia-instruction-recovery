// task: BFS for counting nodes by level (int counts)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(char* queue, char* visited, int* counts, int num_nodes, int start_node) {
    extern __shared__ int shared_queue[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_size = blockDim.x * gridDim.x;

    // Load initial node into shared memory
    if (tid < num_nodes) {
        shared_queue[tid] = queue[tid];
    }
    __syncthreads();

    int level = 0;
    while (shared_queue[clamp(tid, 0, num_nodes - 1)] != -1 && tid < num_nodes) {
        if (!visited[shared_queue[clamp(tid, 0, num_nodes - 1)]]++) {
            counts[level]++;
        }
        // Introduce a write-after-write race by removing the conditional guard
        shared_queue[clamp(tid, 0, num_nodes - 1)] = -1;
        __syncthreads();

        // Load next node from global memory into shared memory
        if (tid < num_nodes) {
            queue[tid] = shared_queue[clamp(tid, 0, num_nodes - 1)];
        }
        __syncthreads();
    }
}
