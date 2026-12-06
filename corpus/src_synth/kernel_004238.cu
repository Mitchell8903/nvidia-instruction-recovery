// task: Batched edge filtering for multiple graphs (float weights)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* weights, // input graph edges weights
    float* filtered_weights, // output filtered edges weights
    int* edge_indices, // indices of edges to keep
    int num_edges, // number of edges in the batch
    int batch_size) // size of the batch
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_edges * batch_size) {
        int edge_index = edge_indices[idx];
        filtered_weights[idx] = weights[edge_index];
    }
}
