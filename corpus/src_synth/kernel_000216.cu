// task: Matrix mean (sum(A[i][j]) / (M*N)) float
// injection_type: safe

#include <cuda_runtime.h>

__device__ float matrix_mean(float* A, long M, long N) {
    __shared__ float s_sum;
    if (threadIdx.x == 0) {
        s_sum = 0.0f;
    }
    __syncthreads();

    long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long row = idx / N;
    long col = idx % N;

    if (row < M && col < N) {
        atomicAdd(&s_sum, A[idx]);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        float mean = s_sum / (M * N);
        A[0] = mean;
    }
}

extern "C" __global__ void kernel_entry(float* A, long M, long N) {
    matrix_mean(A, M, N);
}
