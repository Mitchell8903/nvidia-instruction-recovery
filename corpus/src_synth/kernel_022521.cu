// task: Apply an exploration/exploitation trade-off factor for node selection (ACS, float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ACS (float), nodes (char*), n_nodes (int)
// bounds: ACS >= 0, n_nodes > 0
// launch: grid-stride loop over nodes

__device__ float apply_acs(float acs, char node) {
    // Example simple modification based on ACS
    return node * acs;
}

extern "C" __global__ void kernel_entry(float ACS, char* nodes, int n_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_nodes) {
        return;  // Bounds check
    }

    float modified_node = apply_acs(ACS, nodes[idx]);
    __syncthreads();  // Remove this sync to introduce WAR race

    nodes[idx] = static_cast<char>(modified_node);  // Assuming char can represent the modified value

    __syncthreads();  // Synchronize to ensure all threads are done before exiting
}
