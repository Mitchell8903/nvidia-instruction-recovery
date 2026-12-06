// task: Bellman-Ford iteration using texture memory for edge weights (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define BELLMAN_FORD_ITERATIONS 10

extern "C" __global__ void kernel_entry(
    float* distances, int* edges_from, int* edges_to, float* edge_weights,
    int num_nodes, int num_edges)
{
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    extern __shared__ float shared_distances[];
    shared_distances[threadIdx.x] = distances[node_id];
    __syncthreads();

    for (int iter = 0; iter < BELLMAN_FORD_ITERATIONS; ++iter)
    {
        int edge_index;
        int from_node, to_node;
        float weight;

        if (threadIdx.x == 0)
        {
            edge_index = blockIdx.y * blockDim.x + threadIdx.x;
            if (edge_index >= num_edges) return;

            from_node = edges_from[edge_index];
            to_node = edges_to[edge_index];
            weight = edge_weights[edge_index];
        }
        __syncthreads();

        if (from_node == node_id && to_node < num_nodes)
        {
            float new_distance = shared_distances[from_node] + weight;
            if (new_distance < shared_distances[to_node])
            {
                shared_distances[to_node] = new_distance; // Removed atomicMin for WAW race
            }
        }

        __syncthreads();
    }

    distances[node_id] = shared_distances[threadIdx.x];
}
