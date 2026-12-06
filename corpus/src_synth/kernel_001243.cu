// task: Calculate GRU update gate (z_t = sigmoid(W_xz * x_t + W_hz * h_{t-1} + b_z)) for float32.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(
    const float* W_xz, const float* W_hz, const float* b_z,
    const float* x_t, const float* h_tm1,
    float* z_t,
    int batch_size, int hidden_size
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Compute indices
    long long idx_xz = (long long)bid * batch_size * hidden_size + (long long)tid;
    long long idx_hz = (long long)bid * batch_size * hidden_size + (long long)tid + batch_size * hidden_size;
    long long idx_b_z = bid * hidden_size + tid;

    long long idx_x_t = (long long)bid * batch_size * hidden_size + (long long)tid;
    long long idx_h_tm1 = (long long)(bid - 1) * batch_size * hidden_size + (long long)tid;

    // Compute z_t
    float wxz = W_xz[idx_xz];
    float w_hz = W_hz[idx_hz];
    float bz = b_z[idx_b_z];

    float x_t_val = x_t[idx_x_t];
    float h_tm1_val = h_tm1[idx_h_tm1];

    float z_t_val = sigmoid(wxz * x_t_val + w_hz * h_tm1_val + bz);

    // Write to output
    z_t[idx_xz] = z_t_val;
}
