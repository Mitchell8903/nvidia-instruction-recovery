// task: Generate learnable positional embedding for a float sequence (lookup by index)
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(float* pos_embeddings, int seq_len, int num_positions, int embedding_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len) return;

    for (int i = 0; i < num_positions; ++i) {
        float angle_rads = static_cast<float>(idx) / static_cast<float>(num_positions);
        for (int d = 0; d < embedding_dim; ++d) {
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            pos_embeddings[idx * embedding_dim + d] = sin(angle_rads * (2 * d + 1));
        }
    }
}
