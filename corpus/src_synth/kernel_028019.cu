// task: Apply a frequency shifter with a very slow LFO (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* input, size_t input_size, float* output, size_t output_size, float lfo_freq, float sample_rate
// bounds: 0 <= input_index < input_size, 0 <= output_index < output_size, lfo_freq > 0, sample_rate > 0
// launch: threads per block: min(256, ceil(output_size / grid_size))
extern "C" __global__ void kernel_entry(float* input, size_t input_size, float* output, size_t output_size, float lfo_freq, float sample_rate) {
    long long output_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_index >= output_size) return;

    // Calculate LFO phase
    float phase = fmodf(output_index * lfo_freq / sample_rate, 1.0f);

    // Interpolate between two samples in the input array based on the LFO phase
    int base_index = static_cast<int>(phase * (input_size - 1));
    float fraction = phase * (input_size - 1) - base_index;

    __shared__ float shared_input[256];
    shared_input[threadIdx.x] = input[base_index + threadIdx.x];
    // Removed __syncthreads() here to create a race condition

    if (threadIdx.x == 0 || threadIdx.x == 1) {
        shared_input[threadIdx.x] = input[base_index + (threadIdx.x == 1)];
    }
    __syncthreads();

    // Interpolate linearly
    output[output_index] = shared_input[0] * (1.0f - fraction) + shared_input[1] * fraction;
}
