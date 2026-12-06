// task: Transformer encoder attention mask generation (padding only) for bool
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_mask: [batch_size, seq_len] - input attention mask
//         output_mask: [batch_size, seq_len, seq_len] - output attention mask to be filled with padding masks
// bounds: 0 <= batch_size <= max_batch_size
//         0 <= seq_len <= max_seq_len
// launch: gridDim.x = (max_batch_size + blockDim.x - 1) / blockDim.x
//         gridDim.y = (max_seq_len + blockDim.y - 1) / blockDim.y
//         blockDim.x and blockDim.y are powers of two for efficient shared memory usage

extern "C" __global__ void kernel_entry(bool* input_mask, bool* output_mask, int max_batch_size, int max_seq_len) {
    const int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int seq_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (batch_idx >= max_batch_size || seq_idx >= max_seq_len) return;

    // Fill the output mask with padding masks
    for (int j = 0; j < max_seq_len; ++j) {
        output_mask[batch_idx * max_seq_len * max_seq_len + seq_idx * max_seq_len + j] = !input_mask[seq_idx];
    }
}
