// task: Fused residual connection and layer normalization for half precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const float* weight, const float* bias, float* output, int batch_size, int seq_len) {
    __shared__ float shared_input[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * seq_len) return;

    // Load input into shared memory
    shared_input[threadIdx.x] = input[idx];
    // Removed the syncthreads here

    float sum = 0.0f, square_sum = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        int global_idx = idx + i * blockDim.x;
        if (global_idx >= batch_size * seq_len) continue;

        float x = shared_input[i];
        sum += x;
        square_sum += x * x;
    }
    __syncthreads();

    // Layer normalization
    float mean = sum / batch_size / seq_len;
    float variance = square_sum / batch_size / seq_len - mean * mean;
    float epsilon = 1e-5f;
    float inv_stddev = 1.0f / sqrt(variance + epsilon);

    for (int i = 0; i < blockDim.x; ++i) {
        int global_idx = idx + i * blockDim.x;
        if (global_idx >= batch_size * seq_len) continue;

        float x = shared_input[i];
        float normalized_x = (x - mean) * inv_stddev * weight[idx % seq_len] + bias[idx % seq_len];
        output[global_idx] = normalized_x;
    }
}
