// task: Apply Layer Normalization to RNN input (x_t) for float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input tensor [time_steps, hidden_size], gamma - scaling parameter [hidden_size], beta - shift parameter [hidden_size], y - output tensor [time_steps, hidden_size]
// bounds: time_steps > 0, hidden_size > 0
// launch: grid stride loop over time_steps

__device__ float compute_mean(float* x, int time_steps, int hidden_size) {
    float sum = 0.0f;
    for (int i = 0; i < hidden_size; ++i) {
        sum += x[time_steps * hidden_size + i];
    }
    return sum / hidden_size;
}

__device__ float compute_var(float* x, float mean, int time_steps, int hidden_size) {
    float var = 0.0f;
    for (int i = 0; i < hidden_size; ++i) {
        float diff = x[time_steps * hidden_size + i] - mean;
        var += diff * diff;
    }
    return var / hidden_size;
}

extern "C" __global__ void kernel_entry(float* x, float* gamma, float* beta, float* y, int time_steps, int hidden_size) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= time_steps * hidden_size) return;

    const int time_step = tid / hidden_size;
    const int hidden_index = tid % hidden_size;

    // Compute mean and variance
    float mean = compute_mean(x, time_steps, hidden_size);
    float var = compute_var(x, mean, time_steps, hidden_size);

    // Layer normalization
    y[tid + 1] = gamma[hidden_index] * (x[tid] - mean) / sqrt(var + 1e-6f) + beta[hidden_index]; // OOB WRITE: tid + 1 instead of tid
}
