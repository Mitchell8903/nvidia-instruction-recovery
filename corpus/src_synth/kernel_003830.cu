// task: Graph eccentricity using `thrust::transform_reduce` (int ecc)
// injection_type: divergent_thread

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/transform_reduce.h>

// args:   graph_data: input graph data, num_nodes: number of nodes, distances: output eccentricity
// bounds: num_nodes > 0, graph_data is a valid adjacency list on device
// launch: grid stride loop with dynamic shared memory

__device__ int find_max_distance(const int* distances, int node, int num_nodes) {
    int max_dist = -1;
    for (int i = 0; i < num_nodes; ++i) {
        if (distances[i * num_nodes + node] > max_dist && distances[i * num_nodes + node] != INT_MAX) {
            max_dist = distances[i * num_nodes + node];
        }
    }
    return max_dist;
}

extern "C" __global__ void kernel_entry(const int* graph_data, int num_nodes, int* ecc) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    extern __shared__ int shared_distances[];
    const long long offset = static_cast<long long>(threadIdx.x) * num_nodes;
    for (long long i = 0; i < num_nodes; ++i) {
        shared_distances[offset + i] = graph_data[i * num_nodes + node_id];
    }
    
    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier

    int max_dist = find_max_distance(shared_distances, node_id, num_nodes);
    ecc[node_id] = max_dist;
}
