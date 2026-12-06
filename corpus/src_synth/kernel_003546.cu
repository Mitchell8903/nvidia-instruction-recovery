// task: BFS frontier processing with shared memory queue (int nodes)
// injection_type: safe

#include <cuda_runtime.h>

// args:   node_queue: Pointer to the shared memory queue, front: Front pointer, rear: Rear pointer, num_nodes: Total number of nodes in the graph
// bounds: node_queue is at least 2048 elements long, front and rear are within valid indices for node_queue, num_nodes <= 2047
// launch: grid size and block size determine the number of concurrent frontiers processed

extern "C" __global__ void kernel_entry(int* node_queue, int* front, int* rear, int* visited, int num_nodes) {
    extern __shared__ int shared_queue[];
    int local_idx = threadIdx.x;
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (local_idx < 256) {
        shared_queue[local_idx] = node_queue[front[0]];
    }
    __syncthreads();

    for (int i = 1; local_idx + 256 * i < 2048 && local_idx + 256 * i < num_nodes; ++i) {
        shared_queue[local_idx + 256 * i] = node_queue[front[0] + i];
    }
    __syncthreads();

    if (global_idx >= num_nodes) return;

    int current_node = global_idx;
    while (!atomicCAS(&visited[current_node], -1, 0)) {
        // Busy wait until the node is available
    }

    for (int i = 0; i < 2048 && shared_queue[i] != -1; ++i) {
        int neighbor = shared_queue[i];
        if (neighbor >= num_nodes) break;
        if (!atomicCAS(&visited[neighbor], 0, 1)) {
            // Add neighbor to the queue
            node_queue[*rear] = neighbor;
            atomicAdd(rear, 1);
        }
    }

    __syncthreads();
}
