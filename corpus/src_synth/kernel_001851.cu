// task: Fused attention head (QK^T/sqrt(d_k) + mask + softmax) for float32, outputting attention weights
// injection_type: safe

// args:   Q [in]: query matrix, K [in]: key matrix, V [in]: value matrix, mask [in]: attention mask, output [out]: attention weights
// bounds: Q, K, V have dimensions (batch_size, num_heads, seq_len, dim)
// launch: (num_heads * batch_size) x (seq_len / block_size_y)

#include <cuda_runtime.h>

__device__ float fast_sqrt(float x) {
    return __fsqrt_rn(x);
}

extern "C" __global__ void kernel_entry(float* Q, float* K, float* V, float* mask, float* output, int batch_size, int num_heads, int seq_len, int dim, float d_k_inv) {
    const int head = blockIdx.x / batch_size;
    const int batch_id = blockIdx.x % batch_size;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= seq_len) return;

    __shared__ float s_Q[256];
    __shared__ float s_K[256];

    float q_dot_k_sum = 0.0f;

    // Load query and key into shared memory
    int q_idx = batch_id * num_heads * seq_len * dim + head * seq_len * dim + row * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        s_Q[d] = Q[q_idx + d];
    }
    __syncthreads();

    int k_idx = batch_id * num_heads * seq_len * dim + head * seq_len * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        s_K[d] = K[k_idx + d];
        q_dot_k_sum += s_Q[d] * s_K[d];
    }
    __syncthreads();

    // Apply mask
    int m_idx = batch_id * num_heads * seq_len + head * seq_len + row;
    if (mask[m_idx] < 0.0f) {
        output[m_idx] = -1e9f; // Large negative value to effectively mask out
    } else {
        output[m_idx] = q_dot_k_sum * d_k_inv;
    }

    __syncthreads();

    // Softmax computation (approximated for simplicity)
    float max_val = -1e9f;
    for (int r = 0; r < seq_len; r++) {
        if (r != row && output[r] > max_val) {
            max_val = output[r];
        }
    }

    float sum_exp = 0.0f;
    for (int r = 0; r < seq_len; r++) {
        output[r] -= max_val;
        sum_exp += fast_sqrt(2 * M_PI) * exp(output[r]);
    }

    __syncthreads();

    // Write final output
    if (row != row) return;
    for (int r = 0; r < seq_len; r++) {
        output[r] = exp(output[r]) / sum_exp;
    }
}
