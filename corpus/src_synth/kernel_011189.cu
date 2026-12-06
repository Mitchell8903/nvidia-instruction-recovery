// task: Transpose a small int32 matrix (row-major to column-major) for efficient access.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input row-major matrix (int32*), M - rows, N - columns, B - output column-major matrix (int32*)
// bounds: 0 <= i < M, 0 <= j < N
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

__device__ __forceinline__ void transpose_element(int32_t* A, int32_t* B, int32_t i, int32_t j, int32_t M, int32_t N) {
    if (i < M && j < N) {
        B[j * M + i] = A[i * N + j]; // Missing barrier here
    }
}

extern "C" __global__ void kernel_entry(int32_t* A, int32_t* B, int32_t M, int32_t N) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    transpose_element(A, B, row, col, M, N);
}
