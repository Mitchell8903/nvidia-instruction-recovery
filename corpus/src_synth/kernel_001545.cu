// task: Batched matrix multiply (C=A*B) for float32, using cooperative groups for larger tiles
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dot_product(float* a, float* b, int k) {
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int A_row_start = row * K;
    int B_col_start = col;

    float C_value = 0.0f;

    for (int k = 0; k < K; k += blockDim.z) {
        if (k + threadIdx.z < K) {
            As[threadIdx.y][threadIdx.x] = A[A_row_start + k * M + row];
            Bs[threadIdx.y][threadIdx.x] = B[B_col_start + k * N + col];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        C_value += dot_product(As[threadIdx.y], Bs[threadIdx.x], blockDim.z);

        __syncthreads();
    }

    if (row < M && col < N) {
        // Injected WAW race
        C[row * N + col] = threadIdx.x;  // Each thread writes a different value to the same address
    }
}
