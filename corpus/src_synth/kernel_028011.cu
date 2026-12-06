// task: Reverb using fractional delay lines (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_signal: [input signal array]
// bounds: input_size > 0, delay_line_length > 0, output_buffer_size >= input_size
// launch: grid stride loop
extern "C" __global__ void kernel_entry(float* input_signal, float* fractional_delays, float* output_buffer, int input_size, int delay_line_length) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= input_size) return;

    float sum = 0.0f;
    for (int i = 0; i < delay_line_length; ++i) {
        float delay_index = index - fractional_delays[index % delay_line_length];
        int lower_bound = max(0, static_cast<int>(floor(delay_index)));
        int upper_bound = min(input_size - 1, static_cast<int>(ceil(delay_index)));

        if (lower_bound == upper_bound) {
            sum += input_signal[upper_bound] * (delay_index - lower_bound);
        } else {
            float weight_lower = upper_bound - delay_index;
            float weight_upper = delay_index - lower_bound;
            sum += input_signal[lower_bound] * weight_lower + input_signal[upper_bound] * weight_upper;
        }
    }

    // Removed __syncthreads() to introduce RAW race
    output_buffer[index] = sum;
}
