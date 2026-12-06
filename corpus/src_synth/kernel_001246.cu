// task: Update GRU hidden state (h_t = (1 - z_t) * h_{t-1} + z_t * h~_t) for float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   h_prev: previous hidden state, shape (seq_len, hidden_dim)
//         h_tilde: candidate hidden state, shape (seq_len, hidden_dim)
//         z_t: reset gate, shape (seq_len, hidden_dim)
// bounds: seq_len > 0, hidden_dim > 0
// launch: gridDim.x * blockDim.x >= seq_len

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(float* h_prev, float* h_tilde, float* z_t, int seq_len, int hidden_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len) return;

    for (int i = 0; i < hidden_dim; ++i) {
        float z_t_value = z_t[idx * hidden_dim + i];
        h_prev[idx * hidden_dim + i] = (1.0f - sigmoid(z_t_value)) * h_prev[idx * hidden_dim + i] +
                                       sigmoid(z_t_value) * h_tilde[idx * hidden_dim + i];
    }
}
