// task: Matrix element-wise logical OR (C[i][j]=A[i][j]||B[i][j]) bool
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(bool* C, const bool* A, const bool* B, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int index = y * width + x;
        C[index] = A[index] || B[index];
    }
}
