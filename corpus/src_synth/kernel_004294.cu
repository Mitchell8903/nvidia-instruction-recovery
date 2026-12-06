// task: Graph analysis: node eccentricity calculation (int eccentricity)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   graph: pointer to adjacency list, n_nodes: number of nodes, n_edges: number of edges
// bounds: n_nodes > 0, n_edges >= 0, graph points to a valid adjacency list
// launch: at least one block per node

__device__ int bfs_dist(int *dist, const int *graph, int start, int n_nodes) {
    __shared__ bool visited[32];
    int tid = threadIdx.x;
    if (tid < 32) visited[tid] = false;
    __syncthreads();

    int u = start;
    while (u != -1) {
        if (!visited[u % 32]) {
            visited[u % 32] = true;
            dist[u + 1] = 0; // OOB WRITE: out of bounds write
            __syncthreads();
            break;
        }
        u = graph[u];
    }

    for (int d = 1; d < n_nodes; ++d) {
        int new_u = -1;
        if (!visited[u % 32]) {
            visited[u % 32] = true;
            dist[u] = d;
            __syncthreads();
            break;
        }
        u = graph[u];
    }

    return dist[u];
}

extern "C" __global__ void kernel_entry(int *dist, const int *graph, int n_nodes) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= n_nodes) return;

    bfs_dist(dist, graph, node_id, n_nodes);
}
