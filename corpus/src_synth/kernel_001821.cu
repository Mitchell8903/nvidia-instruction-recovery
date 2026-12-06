// task: Compute Q/K/V linear projections from input for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data of shape (batch_size, seq_len, hidden_size)
// bounds: input is properly aligned and padded to avoid bank conflicts
// launch: grid stride loop over batch_size * seq_len, block size 128 threads

extern "C" __global__ void kernel_entry(float* input, float* Q, float* K, float* V, int batch_size, int seq_len, int hidden_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batch_size * seq_len)) return;

    int batch = idx / seq_len;
    int seq = idx % seq_len;

    // Compute Q, K, V projections
    for (int i = 0; i < hidden_size; ++i) {
        long long q_idx = static_cast<long long>(batch * seq_len + seq) * hidden_size + i;
        long long k_idx = static_cast<long long>(batch * seq_len + seq) * hidden_size + i;
        long long v_idx = static_cast<long long>(batch * seq_len + seq) * hidden_size + i;

        Q[q_idx] = input[q_idx];  // WAW data race here
        K[k_idx] = input[k_idx];
        V[v_idx] = input[v_idx];
    }
}
