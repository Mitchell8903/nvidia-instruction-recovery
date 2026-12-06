// task: Parallel topological sort with worklist (int order)
// injection_type: oob_read

#include <cuda_runtime.h>

#define WORKLIST_SIZE 1024

// args:   int* graph: input graph represented as an adjacency list, int* degrees: input degrees of each node, int n: number of nodes
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ int find_next_node(int* degrees, bool* visited, int size) {
    for (int i = 0; i < size; ++i) {
        if (!visited[i] && degrees[i] == 0) {
            return i;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* graph, int* degrees, bool* visited, int* order, int n) {
    extern __shared__ int worklist[];

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    // Initialize worklist
    if (tid < WORKLIST_SIZE) {
        worklist[tid] = find_next_node(degrees, visited, n);
    }
    __syncthreads();

    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        int node = worklist[lane_id];
        if (node == -1) {
            break;
        }

        order[i] = node;
        visited[node] = true;

        // Decrement degrees of neighboring nodes
        for (int neighbor = graph[node]; neighbor != -1; neighbor = graph[neighbor + 1]) {
            atomicSub(&degrees[neighbor], 1);
        }

        // Update worklist
        if (lane_id == 0) {
            int next_node = find_next_node(degrees, visited, n); // Vulnerability: Out-of-bounds read here
            worklist[lane_id] = next_node;
        }
        __syncthreads();
    }
}
