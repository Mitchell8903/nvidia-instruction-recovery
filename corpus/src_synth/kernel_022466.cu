// task: Initialize shared memory per-block for ant visited nodes (int8).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* visited, int32_t num_nodes) {
    int32_t node_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node_id >= num_nodes) {
        return;
    }
    
    extern __shared__ int8_t shared_visited[];
    int32_t shared_idx = threadIdx.x;
    
    // Initialize shared memory
    shared_visited[shared_idx] = 0;
    if (threadIdx.x == 0) { __syncthreads(); } // Introduce barrier divergence
    
    // Copy to global memory if necessary
    visited[node_id] = shared_visited[shared_idx];
}
