// task: Simulate low-pass filter on `int` audio samples.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float cutoff_frequency (Hz), int* input_samples, int* output_samples, int num_samples, float sample_rate (Hz)
// bounds: 0 < cutoff_frequency <= sample_rate / 2, input_samples and output_samples are valid pointers with at least num_samples elements
// launch: grid stride loop, linear memory access

__device__ float low_pass_filter(float x_n, float prev_x, float alpha) {
    return alpha * x_n + (1.0f - alpha) * prev_x;
}

extern "C" __global__ void kernel_entry(float cutoff_frequency, int* input_samples, int* output_samples, int num_samples, float sample_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    // Calculate alpha
    float dt = 1.0f / sample_rate;
    float rc = 1.0f / (2.0f * M_PI * cutoff_frequency);
    float alpha = dt / (dt + rc);

    // Initialize prev_x for the first element
    if (idx == 0) {
        output_samples[idx] = input_samples[idx];
    } else {
        __shared__ int shared_prev_x;
        if (threadIdx.x == 0) {
            shared_prev_x = input_samples[idx - 1];
        }
        // Removed __syncthreads()

        // Apply low-pass filter
        output_samples[idx] = static_cast<int>(low_pass_filter(input_samples[idx], static_cast<float>(shared_prev_x), alpha));
    }
}
