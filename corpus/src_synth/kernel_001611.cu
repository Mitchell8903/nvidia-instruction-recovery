// task: Add positional encoding to embeddings for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* embeddings, const float* pos_enc, int embed_dim, int seq_len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * embed_dim) return;

    int seq_idx = idx / embed_dim;
    int embed_idx = idx % embed_dim;

    embeddings[idx] += pos_enc[seq_idx * embed_dim + embed_idx]; // Remove __syncthreads() here
}
