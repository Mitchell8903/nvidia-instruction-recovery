// task: Identify dependencies between production tasks (int, graph traversal, BFS/DFS).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   graph: pointer to the graph adjacency list, n: number of nodes, start: starting node for BFS/DFS
// bounds: graph is a valid adjacency list with n nodes, start is within [0, n-1]
// launch: any valid grid/block size

__device__ bool bfs_visit(int* queue, int* visited, int& front, int rear, int node) {
    if (visited[node]) return false;
    visited[node] = 1;
    queue[rear++] = node;
    return true;
}

extern "C" __global__ void kernel_entry(int* graph, int* visited, int n, int start) {
    extern __shared__ int shared_queue[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int qfront = 0, qrear = 0;

    // Initialize shared queue
    if (tid == 0) {
        bfs_visit(shared_queue, visited, qfront, qrear, start);
    }
    __syncthreads();

    while (qfront != qrear) {
        int node = shared_queue[qfront];
        qfront++;
        int* neighbors = graph + node * n;
        for (int i = 0; i < n; i++) {
            if (neighbors[i] != -1 && bfs_visit(shared_queue, visited, qfront, qrear, neighbors[i])) {
                // Removed __syncthreads()
            }
        }
    }
}
