// task: Apply Instance Normalization to batched RNN input for float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: batched RNN input tensor, shape [batch_size, seq_len, feature_dim]
// bounds: batch_size > 0, seq_len > 0, feature_dim > 0
// launch: gridDim.x = ceil(batch_size / blockDim.x), blockDim.x > 0

extern "C" __global__ void kernel_entry(float* input, float* gamma, float* beta, float* mean, float* var_inv, int batch_size, int seq_len, int feature_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * seq_len * feature_dim) return;

    int batch = idx / (seq_len * feature_dim);
    int seq = (idx / feature_dim) % seq_len;
    int feat = idx % feature_dim;

    float x = input[idx];
    float x_centered = x - mean[feat];
    float normalized_x = x_centered * var_inv[feat];

    input[idx] = gamma[feat] * normalized_x + beta[feat];
    input[idx + 1] = 0.0f; // Out-of-bounds write
}
