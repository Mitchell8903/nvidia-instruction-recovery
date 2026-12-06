// task: 2D Max Pooling (2x2 kernel, stride 2)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input data, output: output data
// bounds: input dimensions must be multiples of 2 in both width and height
// launch: gridDim.x = (inputWidth + 1) / 2, gridDim.y = (inputHeight + 1) / 2
extern "C" __global__ void kernel_entry(char* input, char* output, int inputWidth, int inputHeight) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row * 2 < inputHeight && col * 2 < inputWidth) {
        char maxVal = -128; // Assuming input values are in char range [-128, 127]
        for (int i = row * 2; i < (row + 1) * 2; ++i) {
            for (int j = col * 2; j < (col + 1) * 2; ++j) {
                if (input[i * inputWidth + j] > maxVal) {
                    maxVal = input[i * inputWidth + j];
                }
            }
        }
        __syncthreads(); // Introducing barrier divergence
        output[row * inputWidth / 4 + col] = maxVal;
    }
}
