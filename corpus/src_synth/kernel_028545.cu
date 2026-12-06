// task: Compute self-attention output for a single float sequence
// injection_type: safe

#include <cuda_runtime.h>

#define QUERY_LEN 256
#define KEY_LEN 256
#define VALUE_LEN 256

__device__ float dot_product(float* query, float* key, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += query[i] * key[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* query, float* key, float* value, float* output, int seq_len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= seq_len) {
        return;
    }

    float attention_score = dot_product(&query[idx], &key[idx], QUERY_LEN);
    output[idx] = attention_score * value[idx];
}
