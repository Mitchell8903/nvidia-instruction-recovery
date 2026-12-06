// task: 2D forward Db4 DWT separable convolution for columns (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to float input array
// bounds: inputWidth > 0, inputHeight > 0
// launch: inputWidth must be a multiple of 2

extern "C" __global__ void kernel_entry(float* input, int inputWidth, int inputHeight) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= inputHeight || col >= inputWidth) {
        return;
    }

    float db4Coeffs[5] = {-0.125f, 0.6875f, -0.28125f, 0.0625f};
    float db4Scale = 0.70710678118654757f;

    float* inputRow = &input[row * inputWidth];

    // Convolution with Db4 filter for columns
    float temp[5];
    for (int i = -2; i <= 2; ++i) {
        int idx = col + i;
        if (idx < 0) idx = 0;
        if (idx >= inputWidth) idx = inputWidth - 1;
        temp[i + 2] = inputRow[idx];
    }

    float result = 0.0f;
    for (int i = 0; i < 5; ++i) {
        result += db4Coeffs[i] * temp[i];
    }
    result *= db4Scale;

    __syncthreads();

    // Store the result back to global memory
    inputRow[col + 1] = result; // Injected out-of-bounds write
}
