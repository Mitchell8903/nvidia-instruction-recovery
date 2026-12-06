// task: Compute 4x4 HTM multiplication with shared memory tiling (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of size 4x4, B - input matrix of size 4x4, C - output matrix of size 4x4
// bounds: none, assumes square matrices of size 4
// launch: gridDim.x = blockDim.x, gridDim.y = blockDim.y
extern "C" __global__ void kernel_entry(float* A, float* B, float* C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 4 || col >= 4) return; // bounds check

    __shared__ float As[2][2];
    __shared__ float Bs[2][2];

    As[threadIdx.y][threadIdx.x] = A[row * 4 + col];
    Bs[threadIdx.y][threadIdx.x] = B[col * 4 + (threadIdx.y & 1)];

    // Removed the syncthreads() here
    // __syncthreads();

    float sum = 0.0f;
    for (int k = 0; k < 2; ++k) {
        sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    }

    C[row * 4 + col] = sum;

    __syncthreads();
}
