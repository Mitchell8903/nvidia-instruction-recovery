// task: Batched attention with sequence padding mask for float
// injection_type: safe

#include <cuda_runtime.h>

// args:   input (float*), output (float*), seq_lengths (int*), padding_mask (char*), num_queries (int), num_keys (int), query_seq_len (int), key_seq_len (int)
// bounds: 0 <= i < num_queries, 0 <= j < num_keys, 0 <= k < max(query_seq_len, key_seq_len)
// launch: gridDim.x = ceil(num_queries / blockDim.x), blockIdx.x * blockDim.x + threadIdx.x < num_queries, gridDim.y = ceil(num_keys / blockDim.y), blockIdx.y * blockDim.y + threadIdx.y < num_keys

extern "C" __global__ void kernel_entry(float* input, float* output, int* seq_lengths, char* padding_mask, int num_queries, int num_keys, int query_seq_len, int key_seq_len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= num_queries || j >= num_keys) return;

    float sum = 0.0f;
    for (int k = 0; k < query_seq_len; ++k) {
        if ((padding_mask[i * query_seq_len + k] & (1 << j)) != 0) continue;
        const int idx_input = i * query_seq_len * num_keys + k * num_keys + j;
        sum += input[idx_input];
    }

    output[i * num_keys + j] = sum;
}
