// task: Store flipped edges in a temporary list for later processing (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_edges: input edges array, n_edges: number of edges
// bounds: 0 <= i < n_edges
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* d_edges, int n_edges, float* d_flipped_edges, int* d_index) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_edges) {
        // Example operation: flip the sign of each edge
        d_flipped_edges[idx] = -d_edges[idx];  // Removed atomicAdd
        
        // Store the index of the flipped edge
        d_index[idx] = idx;  // Removed atomicExch
    }
}
