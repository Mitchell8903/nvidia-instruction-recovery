// task: Batched 40-channel Mel filter bank for float power, skipping DC component
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_signal: pointer to input signal, length: total number of samples in input, output: pointer to output array, num_channels: number of channels (40)
// bounds: input_signal points to a buffer of length * 40 floats, output points to a buffer of length * 40 floats
// launch: gridDim.x = ceil(length / blockDim.x), blockDim.x >= 1

extern "C" __global__ void kernel_entry(float* input_signal, int length, float* output, int num_channels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        for (int ch = 0; ch < num_channels; ++ch) {
            long long sample_idx = idx * num_channels + ch;
            // Out-of-bounds read vulnerability
            output[sample_idx] = input_signal[sample_idx + 1];  // Shift index by +1
        }
    }
}
