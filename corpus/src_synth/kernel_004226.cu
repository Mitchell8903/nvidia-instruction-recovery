// task: Graph property calculation: average shortest path length approximation (float avg_spl)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   graph_edges: input edge list, each element is a pair of indices (from, to)
// bounds: graph_edges is sorted by from index, no duplicate edges within the same from index
// launch: min blockDim.x = 128, max blockDim.x = 2048

__device__ float calculate_shortest_path(int* distances, int num_nodes) {
    __shared__ int shared_distances[512];
    
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < num_nodes) {
        shared_distances[threadIdx.x] = distances[idx];
    } else {
        shared_distances[threadIdx.x] = INT_MAX;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && idx + s <= num_nodes) { // Modified to allow out-of-bounds read
            shared_distances[threadIdx.x] = min(shared_distances[threadIdx.x], shared_distances[threadIdx.x + s]);
        }
        __syncthreads();
    }

    return shared_distances[0];
}

extern "C" __global__ void kernel_entry(int* graph_edges, int* distances, int num_nodes, float* avg_spl) {
    int from = blockIdx.x * blockDim.x + threadIdx.x;
    if (from < num_nodes) {
        int count = 0;
        for (int i = 0; i < num_nodes; ++i) {
            if (graph_edges[i] == from) {
                count++;
            }
        }
        float spl = calculate_shortest_path(distances + from * num_nodes, num_nodes);
        atomicAdd(avg_spl, spl / count);
    }
}
