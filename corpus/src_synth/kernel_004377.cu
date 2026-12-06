// task: Graph querying: finding nodes with high clustering coefficient (float cc_value)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   cc_value: float, threshold for clustering coefficient
// bounds: none
// launch: grid-stride loop over all nodes

__device__ __forceinline__ float calculate_clustering_coefficient(float degree, int num_neighbors) {
    if (num_neighbors <= 1) return 0.0f;
    return (2.0f * num_neighbors) / (degree * (degree - 1));
}

extern "C" __global__ void kernel_entry(const char* graph_data, const short* degrees, float cc_value, int num_nodes, float* output_cc) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    int neighbor_count = 0;
    for (int i = 0; i <= degrees[node]; ++i) { // Change here: remove bounds check
        short neighbor_node = graph_data[node * degrees[node] + i];
        if (neighbor_node != -1) {
            neighbor_count++;
        }
    }

    float coefficient = calculate_clustering_coefficient(degrees[node], neighbor_count);
    output_cc[node] = (coefficient >= cc_value) ? 1.0f : 0.0f;
}
