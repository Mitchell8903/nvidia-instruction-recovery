// task: Perform color inversion for RGB float image (C[i]=1.0-A[i])
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    const int index = row * width + col;
    C[index] = 1.0f - A[index]; // Removed atomic protection
}
