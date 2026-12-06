// task: Batched linear resampling for multiple `float` audio streams
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input audio data, one channel per row; output: Output audio data, one channel per row; input_length: Length of each input audio stream; output_length: Desired length of each output audio stream; scale_factor: Scaling factor for resampling
// bounds: input_length and output_length are positive integers; scale_factor is a non-negative float
// launch: gridDim.x = (output_length + blockDim.x - 1) / blockDim.x, blockDim.x is power of 2

extern "C" __global__ void kernel_entry(float* input, float* output, int input_length, int output_length, float scale_factor) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < output_length) {
        long long scaled_idx = static_cast<long long>(idx) * static_cast<long long>(scale_factor);
        if (scaled_idx >= 0 && scaled_idx <= input_length) { // Change '<' to '<='
            output[idx] = input[scaled_idx];
        } else {
            output[idx] = 0.0f; // Clamp out of bounds values to 0
        }
    }
}
