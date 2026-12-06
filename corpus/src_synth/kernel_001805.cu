// task: Compute L1 norm for float32 tensor
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    // args:   input - pointer to input tensor, output - pointer to output tensor, width - width of the tensor, height - height of the tensor
    // bounds: width and height are positive integers
    // launch: grid stride loop with 1D block

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height) return;

    float sum = 0.0f;
    for (int col = 0; col < width; ++col) {
        sum += fabs(input[row * width + col]);
    }

    output[row] = sum;
}
