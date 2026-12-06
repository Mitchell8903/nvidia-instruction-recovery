// task: Fused FFN linear layer (MatMul + Bias + ReLU) for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return x > 0 ? x : 0;
}

extern "C" __global__ void kernel_entry(
    const float* input,       // input data, size [batch_size * seq_len * hidden_dim]
    const float* weight,     // weight matrix, size [hidden_dim * out_features]
    const float* bias,       // bias vector, size [out_features]
    float* output,          // output data, size [batch_size * seq_len * out_features]
    int batch_size,           // number of sequences in the batch
    int seq_len,              // length of each sequence
    int hidden_dim,           // dimension of the hidden layer
    int out_features          // dimension of the output features
) {
    const int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int seq_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (batch_idx >= batch_size || seq_idx >= seq_len) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < hidden_dim; ++i) {
        const int input_idx = batch_idx * seq_len * hidden_dim + seq_idx * hidden_dim + i;
        const int weight_idx = i * out_features;
        sum += input[input_idx] * weight[weight_idx];
    }

    __syncthreads(); // Removed barrier

    const int output_idx = batch_idx * seq_len * out_features + seq_idx * out_features;
    output[output_idx] = relu(sum + bias[threadIdx.x]);
}
