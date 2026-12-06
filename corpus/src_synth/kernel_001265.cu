// task: Calculate GRU update gate (z_t = sigmoid(W_xz * x_t + W_hz * h_{t-1} + b_z)) for double.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x_t: input at time t, size [seq_len, batch_size, input_dim]
//         h_prev: hidden state at time t-1, size [batch_size, hidden_dim]
//         W_xz: weight matrix for input, size [hidden_dim, input_dim]
//         W_hz: weight matrix for hidden, size [hidden_dim, hidden_dim]
//         b_z: bias vector, size [hidden_dim]
// bounds: seq_len > 0, batch_size > 0, input_dim > 0, hidden_dim > 0
// launch: gridDim.x = ceil(seq_len / blockDim.x), gridDim.y = batch_size
extern "C" __global__ void kernel_entry(double* x_t, double* h_prev, const double* W_xz, const double* W_hz, const double* b_z, double* z_t) {
    long long seq_len = gridDim.x * blockDim.x;
    long long batch_size = gridDim.y;
    long long input_dim = 0; // Not used in this kernel
    long long hidden_dim = 0; // Not used in this kernel

    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= seq_len) return;

    for (int b = 0; b < batch_size; ++b) {
        double* x_t_b = &x_t[t * batch_size * input_dim + b * input_dim];
        double* h_prev_b = &h_prev[b * hidden_dim];
        double* z_t_b = &z_t[t * batch_size * hidden_dim + b * hidden_dim];

        double sum = 0.0;
        for (int i = 0; i < hidden_dim; ++i) {
            sum += W_xz[i * input_dim] * x_t_b[0];
            sum += W_hz[i * hidden_dim] * h_prev_b[0];
        }
        sum += b_z[0];

        z_t_b[0] = 1.0 / (1.0 + exp(-sum));
    }

    if (threadIdx.x < hidden_dim) { __syncthreads(); } // Introduce barrier divergence
}
