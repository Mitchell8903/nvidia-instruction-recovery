// task: Matrix element-wise equal (C[i][j]=A[i][j]==B[i][j] ? 1.0f : 0.0f) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int row = idx / width;
    int col = idx % width;

    __shared__ float s_A[256];
    __shared__ float s_B[256];

    s_A[threadIdx.x] = A[row * width + col];
    s_B[threadIdx.x] = B[row * width + col];
    if (threadIdx.x < 128) { __syncthreads(); } // Injected barrier divergence

    C[row * width + col] = (s_A[threadIdx.x] == s_B[threadIdx.x]) ? 1.0f : 0.0f;
}
