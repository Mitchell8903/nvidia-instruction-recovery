// task: Apply a sparse attention mask (boolean) to scores for float32
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* scores, // Input scores tensor of shape [batch_size, num_heads, seq_len, seq_len]
    bool* mask,   // Sparse attention mask of shape [batch_size, num_heads, seq_len, seq_len]
    int batch_size, // Batch size
    int num_heads,  // Number of heads
    int seq_len     // Sequence length
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * num_heads * seq_len * seq_len) return;

    int b = idx / (num_heads * seq_len * seq_len);
    int h = (idx / (seq_len * seq_len)) % num_heads;
    int i = (idx / seq_len) % seq_len;
    int j = idx % seq_len;

    if (mask[b * num_heads * seq_len * seq_len + h * seq_len * seq_len + i * seq_len + j]) {
        scores[idx + 1] = 0.0f; // Out-of-bounds write
    }
}
