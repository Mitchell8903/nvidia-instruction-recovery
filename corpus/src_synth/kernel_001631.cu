// task: Generate causal attention mask for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ bool is_valid_index(int index, int max_index) {
    return index >= 0 && index < max_index;
}

extern "C" __global__ void kernel_entry(float* causal_mask, const float* query, const float* key, int batch_size, int seq_len, int head_dim) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (!is_valid_index(b, batch_size)) return;

    int q = blockIdx.y * blockDim.y + threadIdx.y;
    if (!is_valid_index(q, seq_len)) return;

    for (int k = 0; k < seq_len; ++k) {
        causal_mask[b * seq_len * seq_len + q * seq_len + k] = k <= q ? 1.0f : -1e9f;
    }
}
