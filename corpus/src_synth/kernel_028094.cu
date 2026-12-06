// task: Pitch shifting without time stretching using granular synthesis (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_signal: pointer to input signal, output_signal: pointer to output signal, num_samples: number of samples in the input signal, shift_amount: amount to shift (in samples), window_size: size of the analysis and synthesis windows
// bounds: num_samples > 0, window_size > 0, window_size <= num_samples, shift_amount >= -window_size, shift_amount <= window_size
// launch: grid stride loop with block size of at least 1

extern "C" __global__ void kernel_entry(float* input_signal, float* output_signal, int num_samples, int shift_amount, int window_size) {
    const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= num_samples) return;

    int analysis_window_start = max(0, global_idx - window_size);
    int synthesis_window_start = max(0, global_idx + shift_amount - window_size);

    float analysis_window_sum = 0.0f;
    for (int i = 0; i < window_size; ++i) {
        analysis_window_sum += input_signal[analysis_window_start + i];
    }

    float synthesis_window_sum = 0.0f;
    for (int i = 0; i < window_size; ++i) {
        synthesis_window_sum += input_signal[synthesis_window_start + i];
    }

    output_signal[global_idx] = analysis_window_sum / window_size + synthesis_window_sum / window_size;
}
