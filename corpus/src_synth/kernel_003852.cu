// task: Closeness centrality with `double` precision sum (double centrality)
// injection_type: safe

#include <cuda_runtime.h>

// args:   node_count (number of nodes), adjacency_matrix (pointer to adjacency matrix), centrality_array (pointer to centrality array)
// bounds: node_count > 0, adjacency_matrix is a square matrix with dimensions [node_count][node_count]
// launch: grid size and block size should be chosen based on the number of nodes
extern "C" __global__ void kernel_entry(int node_count, double *adjacency_matrix, double *centrality_array) {
    long long int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= node_count) return;

    double sum = 0.0;
    for (long long int j = 0; j < node_count; ++j) {
        if (adjacency_matrix[idx * node_count + j] > 0) {
            sum += centrality_array[j];
        }
    }

    __syncthreads();

    // Reduction to get the final sum
    for (long long int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, stride);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        centrality_array[idx] = sum;
    }
}
