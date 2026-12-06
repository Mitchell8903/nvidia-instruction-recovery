// task: Graph embedding calculation using DeepWalk (float embedding)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input_matrix, 
    float* __restrict__ output_embedding,
    int num_nodes,
    int embedding_dim)
{
    long long node_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node_id >= num_nodes) {
        return;
    }

    for (int i = 0; i <= embedding_dim; ++i) { // Introduce out-of-bounds write
        output_embedding[node_id * embedding_dim + i] = input_matrix[node_id * embedding_dim + i];
    }
}
