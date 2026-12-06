// task: GEMM (float) C=A*B, with warp-level matrix product within blocks
// injection_type: safe

#include <cuda_runtime.h>

__device__ float warp_reduce_sum(float val) {
    for (int i = 16; i > 0; i >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, i);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; k += 16) {
        __shared__ float As[32][16];
        __shared__ float Bs[16][32];

        int a_row = row * K + k;
        int b_col = col + k;

        if (a_row < M && k < K) As[threadIdx.y][threadIdx.x] = A[a_row * K + k];
        else As[threadIdx.y][threadIdx.x] = 0.0f;

        if (k < K && b_col < N) Bs[threadIdx.y][threadIdx.x] = B[k * N + b_col];
        else Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int i = 0; i < 16; ++i) {
            sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }

        __syncthreads();
    }

    int c_idx = row * N + col;
    C[c_idx] = warp_reduce_sum(sum);
}
