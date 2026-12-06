// task: Network graph shortest path (Dijkstra variant, int bus indices, shared memory prio queue)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_graph: pointer to graph adjacency matrix, n_nodes: number of nodes, s_node: start node index
// bounds: n_nodes > 0, 0 <= s_node < n_nodes, d_graph is a valid pointer to an int[n_nodes][n_nodes] matrix with bus indices
// launch: grid-stride loop for parallel path finding

__device__ void dijkstra_update(int* distances, const int* graph, int node, int n_nodes) {
    if (distances[node] == -1 || node >= n_nodes) return;
    __shared__ int shared_distances[256];
    int tid = threadIdx.x;
    shared_distances[tid] = distances[node];
    __syncthreads();

    for (int neighbor = 0; neighbor <= n_nodes; ++neighbor) { // Injected out-of-bounds read
        if (graph[node * n_nodes + neighbor] != -1 && shared_distances[tid] + graph[node * n_nodes + neighbor] < distances[neighbor]) {
            distances[neighbor] = shared_distances[tid] + graph[node * n_nodes + neighbor];
        }
    }
}

extern "C" __global__ void kernel_entry(int* distances, const int* graph, int s_node, int n_nodes) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n_nodes) return;

    // Initialize distances
    if (node == s_node) distances[node] = 0;
    else distances[node] = -1;

    for (int i = 0; i < n_nodes; ++i) {
        dijkstra_update(distances, graph, node, n_nodes);
    }
}
