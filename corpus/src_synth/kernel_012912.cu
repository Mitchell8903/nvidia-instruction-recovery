// task: Channel-wise Softmax activation for 3D float tensor
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input - input 3D tensor, output - output 3D tensor, channels - number of channels, rows - number of rows, cols - number of columns
// bounds: input and output tensors must be allocated with the same dimensions, channels, rows, cols. indices are non-negative.
// launch: gridDim.x = rows * cols, blockDim.x = channels

extern "C" __global__ void kernel_entry(float* input, float* output, int channels, int rows, int cols) {
    const long long idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;

    // Compute the maximum value for numerical stability
    float max_val = -1.0e20f;
    for (int c = 0; c < channels; ++c) {
        const long long input_idx = idx * channels + c;
        if (input[input_idx] > max_val) {
            max_val = input[input_idx];
        }
    }

    // Compute the softmax values
    float sum_exp = 0.0f;
    for (int c = 0; c < channels; ++c) {
        const long long input_idx = idx * channels + c;
        output[input_idx] = exp(input[input_idx] - max_val);
        sum_exp += output[input_idx];
    }

    // Normalize the softmax values
    if (threadIdx.x % 2 == 0) { __syncthreads(); }  // Divergent barrier
    for (int c = 0; c < channels; ++c) {
        const long long output_idx = idx * channels + c;
        output[output_idx] /= sum_exp;
    }
}
