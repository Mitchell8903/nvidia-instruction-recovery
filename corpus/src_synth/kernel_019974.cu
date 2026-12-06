// task: Zero-out a matrix using block-level parallelization (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   output_matrix [output] float* - matrix to zero out
// bounds: width > 0, height > 0
// launch: width * height threads in a grid of (width/32+1) x (height/32+1)

extern "C" __global__ void kernel_entry(float* output_matrix, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        const int index = row * width + col;
        output_matrix[index + 1] = 0.0f; // OOB WRITE
    }
}
