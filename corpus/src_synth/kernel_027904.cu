// task: Digital reverberator - All-pass filters for Schroeder-Moorer (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_signal - pointer to input float array, length N
// bounds: input_signal points to a valid array of at least N floats
// launch: (N + 255) / 256, 1, 1

extern "C" __global__ void kernel_entry(float* input_signal, int N, float* output_signal) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Local variables
    float filtered_sample = input_signal[idx];
    float feedback = 0.7f; // Example feedback coefficient

    for (int i = 1; i <= 50; ++i) { // All-pass filter stages
        int delay_index = idx - i * 2;
        if (delay_index >= 0 && delay_index < N) {
            filtered_sample += feedback * input_signal[delay_index];
            input_signal[delay_index] = filtered_sample - feedback * input_signal[delay_index]; // Removed atomicExch to introduce WAW race
        }
    }

    output_signal[idx] = filtered_sample;
}
