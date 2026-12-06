// task: Perform graph traversal on PRM roadmap using BFS (int, global queue).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ __forceinline__ bool is_valid_node(int node, int num_nodes) {
    return node >= 0 && node < num_nodes;
}

extern "C" __global__ void kernel_entry(int start_node, int* nodes, int** edges, int num_nodes, int* visited, int* queue, int* front, int* rear) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_nodes) return;

    __shared__ int shared_queue[1024];
    shared_queue[threadIdx.x] = 0;
    __syncthreads();

    if (tid == 0) {
        front[0] = 0;
        rear[0] = 0;
        queue[0] = start_node;
        visited[start_node] = 1;
    }
    __syncthreads();

    while (front[0] <= rear[0]) {
        int current_node = queue[front[0]];
        front[0]++;

        for (int i = 0; i < nodes[current_node]; ++i) {
            int neighbor = edges[current_node][i];
            if (is_valid_node(neighbor, num_nodes) && visited[neighbor] == 0) {
                __syncthreads();
                shared_queue[threadIdx.x] = neighbor;
                __syncthreads();

                atomicAdd(&rear[0], 1);
                queue[atomicAdd(front, 1)] = neighbor;
                __syncthreads();
                if (tid % 2 == 0) visited[neighbor] = 1; // Divergent barrier
            }
        }
    }
}
