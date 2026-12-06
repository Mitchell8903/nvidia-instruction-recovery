// task: Rank-1 update (C=C + alpha*X*Y^T) float
// injection_type: safe

#include <cuda_runtime.h>

// args:   C (output matrix), alpha (scalar), X (input vector), Y (input vector)
// bounds: C is n x m, X is n, Y is m
// launch: gridDim.x * blockDim.x = n, gridDim.y * blockDim.y = m

__device__ float dotProduct(int n, const float* A, const float* B) {
    __shared__ float sharedA[256];
    __shared__ float sharedB[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    sharedA[tid] = (i < n) ? A[i] : 0.0f;
    sharedB[tid] = (tid < n) ? B[i] : 0.0f;
    __syncthreads();

    float sum = 0.0f;
    for (int j = tid; j < n; j += blockDim.x) {
        sum += sharedA[j] * sharedB[j];
    }
    __syncthreads();

    return sum;
}

extern "C" __global__ void kernel_entry(float* C, float alpha, const float* X, const float* Y) {
    int m = blockDim.y * gridDim.y;
    int n = blockDim.x * gridDim.x;

    int xIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int yIdx = blockIdx.y * blockDim.y + threadIdx.y;

    if (xIdx >= n || yIdx >= m) return;

    float dot = dotProduct(n, X, Y);
    C[yIdx * n + xIdx] += alpha * dot;
}
