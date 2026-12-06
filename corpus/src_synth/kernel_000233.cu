// task: Backward substitution for block upper triangular system (U*X=B) float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   U - input matrix (block upper triangular), X - output vector, B - input vector
// bounds: U is a square matrix of size N x N, X and B are vectors of size N
// launch: gridDim.x = 1; blockDim.x = N / 32 + 1

__device__ void backwardSubstitute(const float* __restrict__ U, float* __restrict__ X, const float* __restrict__ B, int N) {
    extern __shared__ float s_X[];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    s_X[threadIdx.x] = B[idx];
    __syncthreads();

    for (int i = idx; i > 0; i--) {
        s_X[threadIdx.x] -= U[i * N + idx] * X[i - 1]; // Out-of-bounds write here
    }

    X[idx] = s_X[threadIdx.x] / U[idx * N + idx];
}

extern "C" __global__ void kernel_entry(const float* __restrict__ U, float* __restrict__ X, const float* __restrict__ B, int N) {
    backwardSubstitute(U, X, B, N);
}
