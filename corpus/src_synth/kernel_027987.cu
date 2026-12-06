// task: Pitch shifter (float, phase vocoder analysis, resynthesis with shifted phases)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_signal: [input signal buffer], output_signal: [output signal buffer], phase_shifts: [array of phase shifts], num_samples: [number of samples], window_size: [window size]
// bounds: 0 <= i < num_samples, 0 <= j < window_size
// launch: grid stride loop with block size (1, 1, 1), grid dimensions (num_samples + window_size - 1, 1, 1)

extern "C" __global__ void kernel_entry(float* input_signal, float* output_signal, float* phase_shifts, int num_samples, int window_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples + window_size - 1) return;

    const int sample_idx = idx < window_size ? 0 : idx - window_size + 1;
    const int shift_idx = sample_idx % window_size;

    float sum = 0.0f;
    for (int j = 0; j <= window_size; ++j) { // Out-of-bounds read: change '<' to '<='
        if (sample_idx + j < num_samples) {
            sum += input_signal[sample_idx + j] * cosf(j * phase_shifts[shift_idx]);
        }
    }

    output_signal[idx] = sum;
}
