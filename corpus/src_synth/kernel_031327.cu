// task: Calculate permeability tensor from directional data (double, 3x3 matrix assembly)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input 3x3 double matrix in global memory, B - output double matrix in shared memory, C - direction vector in global memory
// bounds: A must be a valid 3x3 matrix with dimensions (3,3), C must have 3 elements
// launch: Launch with grid size of at least 1 block, and block size of at least 1 thread

extern "C" __global__ void kernel_entry(double* A, double B[3][3], double* C) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 3 || col >= 3) return;

    __shared__ double shared_A[3][3];
    shared_A[row][col] = A[row * 3 + col];

    if (threadIdx.x < 2) { __syncthreads(); } // Divergent barrier

    B[row][col] = 0.0;
    for (int i = 0; i < 3; ++i) {
        B[row][col] += shared_A[row][i] * C[i];
    }
}
