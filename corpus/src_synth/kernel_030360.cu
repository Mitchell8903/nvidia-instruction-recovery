// task: FEM element contribution to a specific global row (float, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_global_row - pointer to global row, n_nodes - number of nodes in the FEM element, node_ids - array of node IDs for the FEM element, weights - array of weights for the FEM element, local_row - local contribution to the global row
// bounds: 0 <= i < n_nodes, 0 <= node_ids[i] < max_nodes_per_element, d_global_row is aligned to float size
// launch: gridDim.x = num_elements, blockDim.x = n_threads_per_element

__device__ void update_global_row(float* __restrict__ global_row, int n_nodes, const int* __restrict__ node_ids, const float* __restrict__ weights, float local_row) {
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id < n_nodes) {
        int global_idx = node_ids[thread_id];
        atomicAdd(&global_row[global_idx], local_row * weights[thread_id]);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ d_global_row, int* __restrict__ node_ids, float* __restrict__ weights, int n_nodes) {
    update_global_row(d_global_row + blockIdx.x, n_nodes, node_ids + blockIdx.x * n_nodes, weights + blockIdx.x * n_nodes, __fmaf_rn(__ldg(&d_global_row[blockIdx.x]), 1.0f, 0.0f));
}
