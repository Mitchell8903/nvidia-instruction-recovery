// task: Connected Components (CC) label propagation (int labels)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input graph edges as pairs of node indices
// bounds: data is a 2D array with dimensions [num_edges, 2] where each row contains a pair (i, j)
// launch: any grid/block size
extern "C" __global__ void kernel_entry(int* data, int num_edges, int* labels) {
    long long edge_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (edge_idx < num_edges) {
        int i = data[edge_idx * 2];
        int j = data[edge_idx * 2 + 1];

        // Bounds check for shared memory access
        __shared__ int s_label_i, s_label_j;

        // Initialize shared memory
        if (threadIdx.x == 0) {
            s_label_i = labels[i];
            s_label_j = labels[j];
        }
        __syncthreads();

        // Propagate label from i to j
        if (s_label_i < s_label_j) {
            if (threadIdx.x % 2 == 0) {  // Divergent barrier
                labels[j] = s_label_i;
            }
        }

        // Ensure all writes are completed before exiting block
        __syncthreads();
    }
}
