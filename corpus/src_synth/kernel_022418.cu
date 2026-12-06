// task: Reset ant's visited node flags for the next iteration (int8).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *visited_flags, int8_t num_nodes) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id < num_nodes) {
        visited_flags[node_id] = 0; // Reset visited flag
    }
}
