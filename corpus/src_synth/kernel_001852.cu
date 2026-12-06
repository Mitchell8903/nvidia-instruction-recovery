// task: Fused attention head (QK^T/sqrt(d_k) + mask + softmax) for half precision, outputting attention weights
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* Q, float* K, float* V, float* mask, float* output, int n_heads, int seq_len, int d_k) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= seq_len || col >= seq_len) return;

    __shared__ float shared_Q[256];
    __shared__ float shared_K[256];

    // Load Q and K into shared memory
    shared_Q[threadIdx.y] = Q[row * d_k + threadIdx.x];  // Original: if (i < n)
    shared_K[threadIdx.x] = K[col * d_k + threadIdx.y];
    __syncthreads();

    float dot_product = 0.0f;
    for (int i = 0; i <= d_k; ++i) {  // Modified: change "<" to "<="
        dot_product += shared_Q[i] * shared_K[i];
    }

    // Normalize by sqrt(d_k)
    dot_product /= sqrt(static_cast<float>(d_k));

    // Apply mask
    if (col < row || row > seq_len - n_heads || col > seq_len - n_heads) {
        dot_product = -INFINITY;
    }
    __syncthreads();

    // Softmax
    float sum_exp = 0.0f;
    for (int i = 0; i < seq_len; ++i) {
        sum_exp += exp(dot_product);
    }

    float output_value = exp(dot_product) / sum_exp;

    // Store output
    if (col == row) {
        output[row * seq_len + col] = output_value;
    }
}
