// task: Float 1D Noise Reduction using spectral subtraction
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_signal (input signal array), noise_estimate (estimated noise array), output_signal (output signal array)
// bounds: input_signal length is N, noise_estimate length is M, M <= N
// launch: grid size 1, block size 256

extern "C" __global__ void kernel_entry(float* input_signal, float* noise_estimate, float* output_signal, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float signal_value = input_signal[idx];
    float noise_value = 0.0f;

    for (int i = 0; i <= M; ++i) { // Change < to <=
        if (idx - i >= 0 && idx - i < N) {
            noise_value += noise_estimate[idx - i];
        }
        if (idx + i < N) {
            noise_value += noise_estimate[idx + i];
        }
    }

    float spectral_subtracted_value = signal_value - noise_value / M;
    output_signal[idx] = max(0.0f, spectral_subtracted_value);
}
