// task: FEM nodal force vector assembly (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double compute_force(double node_value, double element_value) {
    // Dummy computation for demonstration
    return node_value * element_value;
}

extern "C" __global__ void kernel_entry(
    const double* __restrict__ node_values,
    const double* __restrict__ element_values,
    double* __restrict__ force_vector,
    int nodes_per_element,
    int elements_per_block,
    int block_id
) {
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_index < elements_per_block) {
        int node_offset = global_index * nodes_per_element;
        double local_force = 0.0;
        
        for (int i = 0; i < nodes_per_element; ++i) {
            long long node_idx = node_offset + i;
            local_force += compute_force(node_values[node_idx], element_values[global_index]);
        }
        
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        
        force_vector[block_id * elements_per_block + global_index] = local_force;
    }
}
