// task: Matrix-matrix multiply (C=A*B) float, shared memory with async copies
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of floats, B - input matrix of floats, C - output matrix of floats
// bounds: A is MxK, B is KxN, C is MxN
// launch: gridDim.x = (M + 15) / 16, blockDim.x = 16, gridDim.y = (N + 15) / 16, blockDim.y = 16

__device__ float shared_A[16][16];
__device__ float shared_B[16][16];

extern "C" __global__ void kernel_entry(const float *A, const float *B, float *C, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float sum = 0.0f;

    for (int k = 0; k < K; k += 16) {
        // Load A and B block into shared memory
        int a_idx = row * K + k;
        int b_idx = k * N + col;

        if (k < K && row < M) shared_A[threadIdx.y][threadIdx.x] = A[a_idx];
        else shared_A[threadIdx.y][threadIdx.x] = 0.0f;

        if (k < K && col < N) shared_B[threadIdx.y][threadIdx.x] = B[b_idx];
        else shared_B[threadIdx.y][threadIdx.x] = 0.0f;

        // Remove the first __syncthreads()
        // __syncthreads();

        // Compute dot product of block rows and block columns
        for (int kk = 0; kk < 16; ++kk) {
            sum += shared_A[threadIdx.y][kk] * shared_B[kk][threadIdx.x];
        }

        // Remove the second __syncthreads()
        // __syncthreads();
    }

    if (row < M && col < N) C[row * N + col] = sum;
}
