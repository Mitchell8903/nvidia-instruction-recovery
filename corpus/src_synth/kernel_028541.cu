// task: Batched scaled dot-product attention scores for float
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float dot_product(float* query, float* key, int seq_len, int head_dim) {
    float sum = 0.0f;
    for (int k = 0; k < head_dim; ++k) {
        sum += query[k] * key[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* query, float* key, float* value, float* output, int n_heads, int seq_len, int head_dim) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_heads * seq_len * seq_len) return;

    int i = index / (seq_len * seq_len);
    int j = (index / seq_len) % seq_len;
    int k = index % seq_len;

    float score = dot_product(query + i * head_dim, key + j * head_dim, seq_len, head_dim);
    output[i * seq_len * seq_len + j * seq_len + k + 1] = score; // Injected out-of-bounds write
}
