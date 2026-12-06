// task: Matrix element-wise lgamma (C[i][j]=lgamma(A[i][j])) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of floats, C - output matrix of floats
// bounds: A and C have dimensions MxN
// launch: Grid dim is (M/blockDim.x+1, N/blockDim.y+1), Block dim is (blockDim.x, blockDim.y)

__device__ float safe_lgamma(float x) {
    if (x <= 0.0f) return -__FLT_MAX__;
    return lgamma(x);
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        // Injected WAW data race
        atomicExch(C + row * N + col, safe_lgamma(A[row * N + col]));
    }
}
