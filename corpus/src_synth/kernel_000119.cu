// task: Matrix element-wise Sigmoid (C[i][j]=1/(1+exp(-A[i][j]))) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float *A, float *C, int M, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        int i = idx / N;
        int j = idx % N;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        C[i * N + j] = sigmoid(A[i * N + j]);
    }
}
