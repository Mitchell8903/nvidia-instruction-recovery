// task: Apply Layer Normalization to LSTM gates pre-activation for half.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* d_gates,
    const float* d_input,
    int num_sequences,
    int num_timesteps,
    int hidden_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sequences * num_timesteps * hidden_size) return;

    int seq_idx = idx / (num_timesteps * hidden_size);
    int tstamp_idx = (idx % (num_timesteps * hidden_size)) / hidden_size;
    int gate_idx = idx % hidden_size;

    const float* input_row = d_input + seq_idx * num_timesteps * hidden_size + tstamp_idx * hidden_size;
    float* gates_row = d_gates + seq_idx * num_timesteps * 4 * hidden_size + tstamp_idx * 4 * hidden_size;

    // Compute mean and variance for the LSTM gate pre-activation
    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = 0; i < hidden_size; ++i) {
        sum += input_row[i];
        sum_sq += input_row[i] * input_row[i];
    }
    __syncthreads();

    float mean = sum / hidden_size;
    float var = sum_sq / hidden_size - mean * mean;

    // Apply Layer Normalization
    for (int i = 0; i < hidden_size; ++i) {
        gates_row[4 * gate_idx + i] = (input_row[i] - mean) / sqrtf(var + 1e-5f);
        gates_row[4 * gate_idx + i + 1] = 1.0f; // Out-of-bounds write
    }
}
