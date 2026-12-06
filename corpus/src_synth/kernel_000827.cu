// task: GEMM for convolution (float32), C=A*B, after Im2Col.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of size MxK, B - kernel of size KxN, C - output matrix of size MxN
// bounds: A is padded to (M+2*pad) x (K+2*pad), B is not padded, C is not padded
// launch: gridDim.x = C.rows, blockDim.x = C.cols

__device__ float dot_product(float *a, float *b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int M, int K, int N) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        __syncthreads(); // Missing sync before write
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += dot_product(&A[row * K + k], &B[k * N + col], 1);
        }
        C[row * N + col] = sum; // Race condition here
    }
}
