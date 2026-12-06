// task: Matrix-matrix multiply (C=A*B) half
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix a, B - input matrix b, C - output matrix c
// bounds: A and B are MxN and NxK respectively; C is MxK
// launch: gridDim.x = (M + blockDim.x - 1) / blockDim.x, 
//         blockDim.x must be less than or equal to 512

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < K) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            sum += A[row * N + i] * B[i * K + col];
        }
        __syncthreads(); // Move this barrier to before the write
        C[row * K + col] = sum;
    }
}
