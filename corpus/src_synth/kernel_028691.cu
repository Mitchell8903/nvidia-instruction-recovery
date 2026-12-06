// task: Batched float matrix-vector product where matrix is row-major and vector column-major
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix (row-major), B - input vector (column-major), C - output vector
// bounds: A is MxN, B is Nx1, C is Mx1
// launch: N threads per block, grid stride loop over rows of C

__device__ float dot_product(float* A, float* B, int M) {
    float sum = 0.0f;
    for (int i = 0; i < M; ++i) {
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M) {
        C[row] = dot_product(&A[row * N], B, N); // Removed __syncthreads()
    }
}
