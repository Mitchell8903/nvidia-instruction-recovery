// task: Softmax application on attention scores (row-wise)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input tensor of attention scores, output: pointer to output tensor for softmax results
// bounds: input is a 2D tensor with dimensions [batch_size, num_heads * key_value_dim], where batch_size > 0, num_heads * key_value_dim > 0
// launch: at least one block per row (batch_size), each thread computes the softmax for its corresponding row

extern "C" __global__ void kernel_entry(float* input, float* output, int batch_size, int num_heads_key_value_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    float max_val = -1.0e20f;
    for (int i = 0; i < num_heads_key_value_dim; ++i) {
        if (input[idx * num_heads_key_value_dim + i] > max_val) {
            max_val = input[idx * num_heads_key_value_dim + i];
        }
    }

    float sum_exp = 0.0f;
    for (int i = 0; i < num_heads_key_value_dim; ++i) {
        output[idx * num_heads_key_value_dim + i] = exp(input[idx * num_heads_key_value_dim + i] - max_val);
        sum_exp += output[idx * num_heads_key_value_dim + i];
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent thread
    for (int i = 0; i < num_heads_key_value_dim; ++i) {
        output[idx * num_heads_key_value_dim + i] /= sum_exp;
    }
}
