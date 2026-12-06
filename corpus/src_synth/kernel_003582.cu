// task: Bellman-Ford single-source shortest path with predecessor tracking (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* dist, float* prev, float* weights, int* edges_from, int* edges_to, int num_nodes, int num_edges) {
    const int tid = threadIdx.x;
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (node_id >= num_nodes) return;

    __shared__ float shared_dist[256];
    __shared__ int shared_prev[256];

    // Initialize shared memory
    shared_dist[tid] = dist[node_id];
    shared_prev[tid] = -1;
    __syncthreads();

    for (int i = 0; i < num_nodes; ++i) {  // Change to num_nodes instead of num_nodes - 1
        float new_dist = shared_dist[tid];
        int new_prev = shared_prev[tid];

        for (int j = tid; j < num_edges; j += blockDim.x) {
            if (edges_from[j] == node_id && dist[edges_to[j]] > new_dist + weights[j]) {
                new_dist = new_dist + weights[j];
                new_prev = edges_to[j];
            }
        }

        __syncthreads();

        shared_dist[tid] = new_dist;
        shared_prev[tid] = new_prev;

        __syncthreads();
    }

    dist[node_id] = shared_dist[tid];
    prev[node_id] = shared_prev[tid];
}
