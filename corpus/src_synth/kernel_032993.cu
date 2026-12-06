// task: Compute the product of two 4x4 complex matrices (complex<float>, shared memory tiling)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: pointer to first matrix, B: pointer to second matrix, C: output matrix
// bounds: A and B are 4x4 matrices in row-major order
// launch: grid size (1,1), block size (4,4)
extern "C" __global__ void kernel_entry(float* A, float* B, float* C) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < 4 && col < 4) {
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            sum += A[row * 4 + k] * B[k * 4 + col];
        }
        C[row * 4 + col] = sum;
    }
}
