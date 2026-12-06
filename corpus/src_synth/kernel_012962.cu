// task: Reverse elements of a 2D float tensor along columns
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols) {
    // args:   input - pointer to the input 2D float tensor
    // bounds: rows > 0, cols > 0
    // launch: (rows * cols + blockDim.x - 1) / blockDim.x threads

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int row = idx / cols;
        int col = idx % cols;
        output[idx] = input[(row * cols) + (cols - 1 - col)];
    }
}
