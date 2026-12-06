// task: Betweenness centrality calculation (graph theory, int bus indices, float counts)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* bus_indices,
    const int* adj_list,
    float* counts,
    int num_buses,
    int num_edges) {
    
    int bus_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (bus_id >= num_buses) return;

    int index_offset = bus_indices[bus_id];
    int count_index = 0;
    for (int i = index_offset; i < index_offset + bus_indices[bus_id + 1] - index_offset; ++i) {
        int neighbor_id = adj_list[i];
        counts[neighbor_id * num_buses + bus_id] += 1.0f;
        count_index++;
    }
}
