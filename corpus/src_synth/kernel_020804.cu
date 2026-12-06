// task: Warp-level block GEMM using __dp4a for int8
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A (input matrix), B (input matrix), C (output matrix)
// bounds: A is m x k, B is k x n, C is m x n
// launch: gridDim.x = (m + 31) / 32, blockDim.x = 32; gridDim.y = (n + 31) / 32, blockDim.y = 32

__device__ int8_t dp4a(int8_t a, int8_t b, int8_t c) {
    return __dp4a(a, b, c);
}

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, int8_t* C, int m, int n, int k) {
    __shared__ int32_t sA[32][16];
    __shared__ int32_t sB[16][32];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int32_t Cval = 0;

    for (int i = 0; i < k / 16; ++i) {
        sA[threadIdx.y][threadIdx.x] = A[row * k + i * 16 + threadIdx.x];
        __syncthreads(); // Move synchronization barrier here
        sB[threadIdx.y][threadIdx.x] = B[(i * 16 + threadIdx.y) * n + col];

        for (int j = 0; j < 16; ++j) {
            Cval += dp4a(sA[j][threadIdx.x], sB[threadIdx.y][j], C[row * n + col]);
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        C[row * n + col] = static_cast<int8_t>(Cval);
    }
}
