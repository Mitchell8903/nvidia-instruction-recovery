// task: Matrix element-wise sigmoid (C[i][j]=1/(1+exp(-A[i][j]))) half
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float sigmoid_half(float x) {
    const float exp_max = 89.0f; // Avoid overflow
    return 1.0f / (1.0f + expf(x > exp_max ? exp_max : -x));
}

extern "C" __global__ void kernel_entry(float* A, float* C, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        long long idx_A = row * cols + col;
        if (threadIdx.x % 2 == 0) {
            __syncthreads(); // Introduce barrier divergence
        }
        C[idx_A] = sigmoid_half(A[idx_A]);
    }
}
