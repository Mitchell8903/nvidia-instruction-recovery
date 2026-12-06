// task: Compute a block of the pseudoinverse of a matrix using SVD, single precision.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *U, float *S, float *Vt, int M, int N) {
    // args:   A - input matrix (M x N), U - output left singular vectors (M x min(M,N)), S - output singular values (min(M,N)), Vt - output right singular vectors (N x min(M,N))
    // bounds: M > 0, N > 0
    // launch: grid stride loop over blocks

    __shared__ float block[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        block[threadIdx.y][threadIdx.x] = A[row * N + col];
        __syncthreads();
    }

    // Perform SVD decomposition and compute pseudoinverse here

    // Pseudoinverse computation
    if (row < N && col < M) {
        float sum = 0.0f;
        for (int k = 0; k < min(M, N); ++k) {
            if (S[k] != 0.0f) {
                block[k][threadIdx.x] = block[k][threadIdx.x] * S[k]; // WAW race here
            }
        }
        U[row * N + col] = sum / S[col];
    }

    __syncthreads();
}
