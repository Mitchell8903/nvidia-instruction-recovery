// task: Float 1D Frequency Shift Keying (FSK) modulation
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_signal: Pointer to the input signal array (float), 
//        output_signal: Pointer to the output signal array (float),
//        sampling_rate: Sampling rate of the signal (int),
//        freq0: Frequency of the first FSK tone (float),
//        freq1: Frequency of the second FSK tone (float),
//        symbol_duration: Duration of one symbol (int),
// bounds: input_signal and output_signal arrays must be at least as long as the input_length
// launch: grid size is (input_length + blockDim.x - 1) / blockDim.x, block size is any

__device__ float compute_tone(float t, float frequency) {
    return sin(2 * M_PI * frequency * t);
}

extern "C" __global__ void kernel_entry(float* input_signal, float* output_signal, int sampling_rate, float freq0, float freq1, int symbol_duration) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= symbol_duration) { // Out-of-bounds read introduced here
        float t = static_cast<float>(idx) / sampling_rate;
        if (input_signal[idx] == 0.0f) {
            output_signal[idx] = compute_tone(t, freq0);
        } else if (input_signal[idx] == 1.0f) {
            output_signal[idx] = compute_tone(t, freq1);
        }
    }
}
