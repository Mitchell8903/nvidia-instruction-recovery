// task: Fused L2 normalization and element-wise multiplication for float embedding
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* embeddings, float* output, int num_embeddings, int embed_dim) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= static_cast<long long>(num_embeddings)) return;  // Removed bounds guard

    float sum_squares = 0.0f;
    for (int i = 0; i < embed_dim; ++i) {
        const int offset = idx * embed_dim + i;
        const float value = embeddings[offset];  // Out-of-bounds read here
        sum_squares += value * value;
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        const int base_idx = blockIdx.x * blockDim.x;
        for (int i = 0; i < blockDim.x && base_idx + i < static_cast<long long>(num_embeddings); ++i) {
            const float reciprocal_norm = 1.0f / sqrt(sum_squares);
            for (int j = 0; j < embed_dim; ++j) {
                const int offset = (base_idx + i) * embed_dim + j;
                output[offset] = embeddings[offset] * reciprocal_norm;
            }
        }
    }

    __syncthreads();
}
