// task: Select events containing specific decay topologies (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int select_decay_topology(int topology) {
    // Example decay topologies: 0 = WZ, 1 = WW, 2 = ZZ, 3 = ttbar
    if (topology == 0 || topology == 1 || topology == 2 || topology == 3) {
        return topology;
    }
    return -1; // Invalid topology
}

extern "C" __global__ void kernel_entry(int* input_topologies, int* output_valid_indices, int num_events) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_events) {
        return;
    }

    int topology = input_topologies[idx];
    // Removed the synchronization barrier here
    int valid_index = select_decay_topology(topology);

    if (valid_index != -1) {
        output_valid_indices[idx] = valid_index; // Race condition occurs here
    } else {
        output_valid_indices[idx] = -1; // Invalid event
    }
}
