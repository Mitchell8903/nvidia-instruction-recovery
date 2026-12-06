// task: Modal synthesis for percussion instruments (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input, // Input signal
    int input_size, // Size of input signal
    float* output, // Output buffer for modal synthesis
    int num_modes, // Number of modes to synthesize
    float* mode_frequencies, // Frequencies of the modes
    float* mode_amplitudes // Amplitudes of the modes
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= input_size) return;

    output[idx] = 0.0f;

    for (int i = 0; i < num_modes; ++i) {
        float frequency = mode_frequencies[i];
        float amplitude = mode_amplitudes[i];
        float t = idx / frequency;
        output[idx] += amplitude * sin(2.0f * M_PI * t);
    }

    // Remove __syncthreads() to introduce WAR race
}
