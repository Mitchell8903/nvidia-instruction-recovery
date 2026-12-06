// task: Float 1D Vibrato Effect (frequency modulation by LFO)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: pointer to input float array
//         output_data: pointer to output float array
//         length: number of elements in input and output arrays
// bounds: input_data and output_data must not be null, length > 0
// launch: gridDim.x * blockDim.x >= length

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        // LFO parameters
        const float lfo_freq = 10.0f; // LFO frequency in Hz
        const float lfo_amp = 2.0f;   // LFO amplitude in samples
        const float sample_rate = 44100.0f;

        // Calculate LFO value
        float lfo_value = sin(2 * M_PI * lfo_freq * idx / sample_rate) * lfo_amp;
        
        // Calculate output value with vibrato
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output_data[idx] = input_data[idx + (long long)lfo_value];
    }
}
