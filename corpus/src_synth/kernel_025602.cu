// task: Transpose a matrix (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, int width, int height) {
    // args:   A - input matrix, B - output matrix, width - width of the matrix, height - height of the matrix
    // bounds: width > 0, height > 0, A is width x height, B is height x width
    // launch: blockDim.x * gridDim.x >= width, blockDim.y * gridDim.y >= height

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        B[row * width + col] = A[col * height + row];
    }
}
