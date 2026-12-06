// task: Batched gather from a 4D tensor (e.g., input to attention for multiple heads) for float32
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   out: output tensor, src: input tensor, indices: gather indices, batch_size: number of batches, seq_len: sequence length, head_dim: dimension per head
// bounds: 0 <= b < batch_size, 0 <= i < seq_len, 0 <= idx < seq_len, 0 <= d < head_dim
// launch: grid stride loop with block size (1, 1, 1)
extern "C" __global__ void kernel_entry(float* out, const float* src, const int* indices, int batch_size, int seq_len, int head_dim) {
    long long b = blockIdx.x * blockDim.x + threadIdx.x;
    long long i = blockIdx.y * blockDim.y + threadIdx.y;

    if (b < batch_size && i < seq_len) {
        int idx = indices[b * seq_len + i];
        // Shift write index by +1
        out[(b * seq_len + i + 1) * head_dim + 0] = src[(b * seq_len + idx) * head_dim + 0];
    }
}
