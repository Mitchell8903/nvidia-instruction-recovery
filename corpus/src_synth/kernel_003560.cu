// task: BFS for reachability with int8 node IDs (bool visited)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_nodes: input node IDs, d_visited: output visited flags, d_queue: input/output queue, gridSize: number of nodes, queueSize: current queue size
// bounds: d_nodes is an array of int8_t with size gridSize, d_visited is an array of bool with size gridSize, d_queue is an array of int32_t with size gridSize
// launch: gridDim.x * blockDim.x should be at least gridSize
extern "C" __global__ void kernel_entry(const int8_t* d_nodes, bool* d_visited, int32_t* d_queue, int gridSize, int queueSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridSize) return;

    // Initialize visited flags
    if (threadIdx.x == 0) {
        for (int i = 0; i < queueSize; ++i) {
            d_visited[d_queue[i]] = true;
        }
    }
    __syncthreads();

    while (queueSize > 0 && idx < gridSize) {
        int node = d_queue[idx % queueSize];
        if (d_visited[node]) continue;

        // Mark as visited
        d_visited[node] = true;

        // Enqueue neighbors
        for (int i = 0; i < gridSize; ++i) {
            if (d_nodes[i] == node && !d_visited[i]) {
                int32_t nextNode = atomicAdd(&queueSize, 1);
                if (nextNode >= gridSize) break;
                d_queue[nextNode] = i;
            }
        }

        __syncthreads();
    }
}
