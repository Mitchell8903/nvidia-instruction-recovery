// task: Compute the product of two 4x4 complex matrices (complex<double>, shared memory tiling)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input matrix A (4x4), B: input matrix B (4x4), C: output matrix C (4x4)
// bounds: None
// launch: Grid size of 1x1, Block size of 2x2

extern "C" __global__ void kernel_entry(double* A, double* B, double* C) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 4 && col < 4) {
        double c_val = 0.0;
        for (int k = 0; k < 4; ++k) {
            c_val += A[row * 4 + k] * B[k * 4 + col];
        }
        C[row * 4 + col] = c_val;
    }
}
