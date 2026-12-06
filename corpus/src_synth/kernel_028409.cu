// task: Batched spectral subtraction with fixed noise profile (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_signal: pointer to input signal batch
//         output_signal: pointer to output signal batch
//         noise_profile: pointer to noise profile
// bounds: input_signal and output_signal must have dimensions [batch_size][signal_length]
// launch: dynamic grid/block size based on input_signal dimensions

__device__ float safe_divide(float numerator, float denominator) {
    return (denominator == 0.0f) ? 0.0f : (numerator / denominator);
}

extern "C" __global__ void kernel_entry(const float* input_signal, float* output_signal, const float* noise_profile, int batch_size, int signal_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * signal_length) return;

    int batch_idx = idx / signal_length;
    int signal_idx = idx % signal_length;

    __shared__ float local_noise_profile[128];
    if (threadIdx.x < 128) {
        local_noise_profile[threadIdx.x] = noise_profile[batch_idx * 128 + threadIdx.x];
    }

    float signal_value = input_signal[idx];
    float noise_value = local_noise_profile[threadIdx.x];

    // Perform spectral subtraction
    float subtracted_value = signal_value - noise_value;
    if (subtracted_value < 0.0f) subtracted_value = 0.0f;

    output_signal[idx] = safe_divide(subtracted_value, noise_value + 1e-6f);
}
