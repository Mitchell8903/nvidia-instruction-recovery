// task: Batched gathering of non-contiguous float embedding segments
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   embeddings (input, pointer to float), indices (input, pointer to int), output (output, pointer to float), num_embeddings (constant, int), embedding_dim (constant, int)
// bounds: 0 <= indices[i] < num_embeddings for all i, 0 <= i < total_elements
// launch: gridDim.x * blockDim.x == total_elements

extern "C" __global__ void kernel_entry(float* embeddings, const int* indices, float* output, const int num_embeddings, const int embedding_dim) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    int index = indices[gid];
    for (int d = 0; d < embedding_dim; ++d) {
        // Inject WAW data race by replacing atomicAdd with a plain write
        output[gid * embedding_dim + d] = embeddings[index * embedding_dim + d]; // Non-atomic write
    }
}
