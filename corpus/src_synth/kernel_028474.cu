// task: Apply Layer Normalization to float embedding, using pre-computed mean and variance
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   embeddings (input embeddings), mean (pre-computed mean), var (pre-computed variance), gamma (scale factor), beta (shift factor)
// bounds: embeddings is a 2D array with dimensions [num_embeddings, embedding_dim]
// launch: num_embeddings * block_size must be a multiple of the grid size

extern "C" __global__ void kernel_entry(float* embeddings, const float* mean, const float* var, const float* gamma, const float* beta) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t num_embeddings = embeddings[0];
    int64_t embedding_dim = embeddings[1];

    if (idx <= num_embeddings * embedding_dim) { // Out-of-bounds write vulnerability
        int64_t embed_idx = idx % embedding_dim;
        float normalized_value = (embeddings[idx] - mean[embed_idx]) / sqrt(var[embed_idx] + 1e-5);
        embeddings[idx] = gamma[embed_idx] * normalized_value + beta[embed_idx]; // Out-of-bounds write
    }
}
