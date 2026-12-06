// task: Matrix diagonal extraction (D[i]=A[i][i]) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, D - output array
// bounds: A is a square matrix with dimensions [N,N], D has size N
// launch: 1D grid and block, gridDim.x = blockDim.x

__device__ float getElement(float* mat, int row, int col, int stride) {
    return mat[row * stride + col];
}

extern "C" __global__ void kernel_entry(float* A, float* D, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // Removed the synchronization barrier
        D[i] = getElement(A, i, i, N);
    }
}
