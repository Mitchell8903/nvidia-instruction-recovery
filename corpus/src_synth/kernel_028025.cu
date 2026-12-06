// task: Apply a dynamically changing notch filter based on input frequency (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculate_notch_factor(float freq_input, float notch_freq, float sample_rate) {
    float normalized_freq = (2.0f * M_PI * freq_input) / sample_rate;
    return 1.0f - 2.0f * cos(normalized_freq);
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int input_size, float freq_input, float notch_freq, float sample_rate) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    float notch_factor = calculate_notch_factor(freq_input, notch_freq, sample_rate);
    output_data[idx] = input_data[idx + 1]; // Out-of-bounds read
}
