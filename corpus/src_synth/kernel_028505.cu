// task: Batched Softmax activation for float logits over embedding dimension
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   logits - input logits with shape [batch_size, embedding_dim]
// bounds: batch_size and embedding_dim are positive integers
// launch: gridDim.x = ceil(batch_size / blockDim.x)
extern "C" __global__ void kernel_entry(float* logits, float* output, int batch_size, int embedding_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    int offset = idx * embedding_dim;
    float max_val = logits[offset];
    for (int i = 1; i < embedding_dim; ++i) {
        if (logits[offset + i] > max_val) {
            max_val = logits[offset + i];
        }
    }

    float sum_exp = 0.0f;
    for (int i = 0; i < embedding_dim; ++i) {
        output[offset + i] = exp(logits[offset + i] - max_val); // WAW race: atomicAdd removed
        sum_exp += output[offset + i];
    }

    for (int i = 0; i < embedding_dim; ++i) {
        output[offset + i] /= sum_exp;
    }
}
