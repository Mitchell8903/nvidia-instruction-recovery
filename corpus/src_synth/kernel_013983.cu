// task: Float 1D Frequency Demodulation (FM, phase differentiator)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_signal: float array of input signal
// bounds: input_signal is at least 2 elements long
// launch: grid size >= 1, block size >= 2

__device__ float calc_phase_diff(float prev_sample, float curr_sample) {
    return atan2f(curr_sample - prev_sample, __fdividef(prev_sample * prev_sample + curr_sample * curr_sample, 2.0f));
}

extern "C" __global__ void kernel_entry(const float* input_signal, float* output_diffs, int signal_len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= signal_len - 1) return;

    float prev_sample = input_signal[idx];
    float curr_sample = input_signal[idx + 1];

    float phase_diff = calc_phase_diff(prev_sample, curr_sample);
    // Inject WAW data race by removing the conditional guard
    output_diffs[0] = phase_diff; // Multiple threads will write to output_diffs[0]
}
