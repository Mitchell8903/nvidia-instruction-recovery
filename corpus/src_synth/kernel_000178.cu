// task: Batched matrix-matrix multiply (C_b=A_b*B_b) half
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_b - input matrix of floats, size MxK
//         B_b - input matrix of floats, size KxN
//         C_b - output matrix of floats, size MxN
// bounds: M > 0, N > 0, K > 0
// launch: gridDim.x * blockDim.x = M, gridDim.y * blockDim.y = N

extern "C" __global__ void kernel_entry(float* A_b, float* B_b, float* C_b) {
    const int M = gridDim.x * blockDim.x;
    const int N = gridDim.y * blockDim.y;
    const int K = blockDim.z;

    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    const long long col = blockIdx.y * blockDim.y + threadIdx.y;

    float sum = 0.0f;
    if (row < M && col < N) {
        for (long long k = 0; k < K; ++k) {
            sum += A_b[row * K + k] * B_b[k * N + col];
        }
        C_b[row * N + col] = sum;
    }
}
