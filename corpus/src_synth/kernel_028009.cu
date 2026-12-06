// task: Soft clip `float` audio samples using a sigmoid curve
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_samples - float pointer to input audio samples
// bounds: input_samples points to valid memory for grid_size * block_size elements
// launch: any positive grid and block size, with enough shared memory per block

extern "C" __global__ void kernel_entry(float* output_samples, const float* input_samples, int grid_size, int block_size) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= static_cast<long long>(grid_size) * block_size) return;

    float sample = input_samples[global_idx];
    __syncthreads(); // Added synchronization barrier
    float clamped_sample = max(-1.0f, min(1.0f, sample));
    float sigmoid_clipped = 1.0f / (1.0f + exp(-clamped_sample));

    output_samples[global_idx] = sigmoid_clipped;
}
