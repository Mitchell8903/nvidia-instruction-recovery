// task: Matrix-matrix product (C=A*B) float, B with leading dimension stride
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A is a matrix of size MxK stored in row-major order
//         B is a matrix of size KxN stored in row-major order with leading dimension stride BStride
//         C is a matrix of size MxN to store the result in row-major order
// bounds: 0 <= M, N, K <= 1024
// launch: gridDim.x = (M + blockDim.x - 1) / blockDim.x
//         gridDim.y = (N + blockDim.y - 1) / blockDim.y
//         blockDim.x * blockDim.y >= M * N
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K, int BStride) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k <= K; ++k) { // out-of-bounds write here
            sum += A[row * K + k] * B[k * BStride + col];
        }
        C[row * N + col] = sum;
    }
}
