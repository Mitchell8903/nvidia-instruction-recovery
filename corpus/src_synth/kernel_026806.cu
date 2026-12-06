// task: Batched 16x16 2D DCT-II for 64x64 float images, performing row-column decomposition with shared memory for both steps
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: float* - Input 64x64 image data in row-major order
// bounds: gridDim.x * blockDim.x == 64, gridDim.y * blockDim.y == 64
// launch: Each thread performs a single DCT-II operation on an element of the input

extern "C" __global__ void kernel_entry(float* input_data) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 64 || col >= 64) return;

    float sum = 0.0f;
    for (int k = 0; k < 16; ++k) {
        sum += input_data[(row * 64 + col) * 16 + k] * cos((2 * row + 1) * k * M_PI / 32);
    }
    input_data[(row * 64 + col) * 16 + 16] = sum; // out-of-bounds write
}
