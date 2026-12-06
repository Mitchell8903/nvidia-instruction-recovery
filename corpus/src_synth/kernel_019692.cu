// task: Transpose a 3x3 matrix (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A[9]: input matrix in row-major order
// bounds: gridDim.x * blockDim.x >= 3 and gridDim.y * blockDim.y >= 3
// launch: (gridDim.x, gridDim.y, 1) with block size (blockDim.x, blockDim.y, 1)
extern "C" __global__ void kernel_entry(float* A) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 3 && col < 3) {
        float value = A[row * 3 + col];
        __syncthreads(); // Remove this barrier
        A[col * 3 + row] = value; // Race condition here
    }
}
