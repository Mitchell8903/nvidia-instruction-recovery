// task: Perform a tensor contraction using cutlass-style kernels for specific dimensions, double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input matrix 1 (double), B: input matrix 2 (double), C: output matrix (double)
// bounds: A and B must be at least MxK and KxN respectively, C must be at least MxN
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N, blockDim.x and blockDim.y must divide M and N

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int M, int K, int N) {
    __shared__ double shared_A[32];
    __shared__ double shared_B[32];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    double sum = 0.0;
    for (int k = 0; k < K; k += blockDim.z) {
        int A_index = row * K + k + threadIdx.z;
        int B_index = k * N + col;
        
        if (A_index < M * K) shared_A[threadIdx.x] = A[A_index];
        else shared_A[threadIdx.x] = 0.0;

        // Removed the sync here
        // __syncthreads();

        for (int i = 0; i < blockDim.z; ++i) {
            sum += shared_A[i] * shared_B[i];
        }

        if (B_index < K * N) shared_B[threadIdx.y] = B[B_index];
        else shared_B[threadIdx.y] = 0.0;

        // Removed the sync here
        // __syncthreads();
    }

    C[row * N + col] = sum;
}
