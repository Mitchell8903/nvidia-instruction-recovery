// task: Batched weighted sum of float embedding vectors (y = sum(w_i * x_i))
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* embeddings, float* weights, float* output, int num_embeddings, int embedding_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_embeddings * embedding_size) return;

    int embedding_idx = idx / embedding_size;
    int element_idx = idx % embedding_size;

    float sum = 0.0f;
    for (int i = 0; i < embedding_size; ++i) {
        long long weight_idx = embedding_idx * embedding_size + i; // oob_read vulnerability here
        if (weight_idx >= embedding_size * num_embeddings) break;
        sum += weights[weight_idx] * embeddings[idx];
    }

    output[idx] = sum;
}
