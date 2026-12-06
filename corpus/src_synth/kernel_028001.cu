// task: Gated reverb (float, applying a noise gate to reverberated audio)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_signal - input audio signal as float array
// bounds: input_size must be a positive multiple of block size
// launch: grid size is (input_size + block_size - 1) / block_size, block size > 0
extern "C" __global__ void kernel_entry(float* input_signal, int input_size, float threshold, float max_gain) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    __shared__ float shared_buffer[256];
    shared_buffer[threadIdx.x] = input_signal[idx];
    // Removed __syncthreads() here

    float gate_value = 0.0f;
    for (int i = 0; i < 256; ++i) {
        if (abs(shared_buffer[i]) > threshold) {
            gate_value = max_gain;
            break;
        }
    }

    input_signal[idx] *= gate_value;
}
