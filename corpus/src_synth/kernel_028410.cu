// task: Batched spectral subtraction with adaptive noise profile update (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_signal: float* - Input signal array.
//        noise_profile: float* - Noise profile array.
//        output_signal: float* - Output signal array.
// bounds: input_signal and output_signal are at least length N.
// launch: gridDim.x * blockDim.x == N
extern "C" __global__ void kernel_entry(float* input_signal, float* noise_profile, float* output_signal) {
    const long long N = gridDim.x * blockDim.x;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Initialize variables
    float signal_sample = input_signal[idx];
    float noise_estimate = 0.0f;
    float output_sample = 0.0f;

    // Adaptive noise profile update
    noise_estimate = noise_profile[idx] * 0.95f + abs(signal_sample) * 0.05f;
    // Remove the if (threadIdx.x == 0) guard
    noise_profile[idx] = noise_estimate;

    // Spectral subtraction
    if (signal_sample > noise_estimate) {
        output_sample = signal_sample - noise_estimate;
    } else {
        output_sample = 0.0f;
    }

    // Inject the write-after-write data race vulnerability
    output_signal[idx] = output_sample; // Plain non-atomic write
}
