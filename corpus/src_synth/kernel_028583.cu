// task: Batched lookup of float embeddings by integer indices from a table
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   embeddings_table - float* of shape [num_embeddings, embedding_dim]
//         indices        - int*  of shape [batch_size]
//         output         - float* of shape [batch_size, embedding_dim]
// bounds: batch_size <= 1024, num_embeddings > 0, embedding_dim > 0
// launch: gridDim.x * blockDim.x >= batch_size

extern "C" __global__ void kernel_entry(float* embeddings_table, int* indices, float* output) {
    const int batch_size = blockDim.x * gridDim.x;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < batch_size) {
        const int embedding_dim = 32; // Assuming a fixed dimension for simplicity
        const int num_embeddings = embeddings_table[0]; // First element is the number of embeddings

        const int embedding_index = indices[index];
        if (embedding_index >= 0 && embedding_index < num_embeddings) {
            const float* embedding = &embeddings_table[1 + embedding_index * embedding_dim];
            for (int i = 0; i < embedding_dim; ++i) {
                output[index * embedding_dim + i] = embedding[i];
            }
        } else {
            // Handle invalid index by setting output to zero
            for (int i = 0; i < embedding_dim; ++i) {
                output[index * embedding_dim + i] = 0.0f;
            }
        }

        __syncthreads(); // Introduce barrier divergence here
    }
}
