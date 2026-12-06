// task: Select next node using tournament selection from a subset of candidates (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   nodes - array of candidate double values
// bounds: nodes is at least 2 elements long
// launch: gridDim.x * blockDim.x must be equal to or greater than the number of candidates

__device__ double select_next_node(const double* nodes, int num_candidates) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_candidates) return 0.0; // Out of bounds check

    __shared__ double shared_nodes[128];
    shared_nodes[threadIdx.x] = nodes[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            int opponent_idx = threadIdx.x + s;
            if (opponent_idx < num_candidates && shared_nodes[threadIdx.x] < nodes[opponent_idx]) {
                shared_nodes[threadIdx.x] = nodes[opponent_idx];
            }
        }
        __syncthreads();
    }

    return shared_nodes[0];
}

extern "C" __global__ void kernel_entry(const double* nodes, double* result, int num_candidates) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_candidates) return; // Out of bounds check

    result[idx] = select_next_node(nodes, num_candidates);
}
