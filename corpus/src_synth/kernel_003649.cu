// task: PageRank on batched graphs (float ranks)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int num_nodes, int* offsets, float* values, float* in_degrees, float* out_degrees, float* ranks, float damping, float tolerance, int max_iterations) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_nodes) return;

    __shared__ float shared_ranks[256];
    shared_ranks[threadIdx.x] = ranks[row];
    __syncthreads();

    float new_rank = 0.0f;
    for (int i = offsets[row]; i <= offsets[row + 1]; ++i) { // Change '<' to '<='
        int neighbor = values[i];
        new_rank += out_degrees[neighbor] * shared_ranks[neighbor]; // Change 'out_degrees[neighbor]' to 'out_degrees[neighbor + 1]'
    }
    new_rank = (1 - damping) / num_nodes + damping * new_rank;

    ranks[row] = new_rank;
}
