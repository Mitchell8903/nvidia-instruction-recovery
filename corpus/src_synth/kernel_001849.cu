// task: Compute gradients for Softmax across rows for float32
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width,
    int height)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }

    // Compute softmax for the current row
    float max_val = -1e38f;
    for (int i = 0; i < width; ++i) {
        max_val = fmaxf(max_val, input[row * width + i]);
    }

    float sum_exp = 0.0f;
    for (int i = 0; i < width; ++i) {
        output[row * width + i] = expf(input[row * width + i] - max_val);
        sum_exp += output[row * width + i];
    }

    // Normalize to get softmax values
    for (int i = 0; i < width; ++i) {
        output[row * width + i] /= sum_exp;
    }
}
