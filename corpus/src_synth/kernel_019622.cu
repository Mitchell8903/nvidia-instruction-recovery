// task: Fuse Jacobian calculation and JtJ, JtE accumulation (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* J,      // Input: Jacobian matrix (MxN)
    float* JtJ,   // Output: Symmetric JtJ matrix (NxN)
    float* JtE,   // Output: JtE vector (Nx1)
    const float* E, // Input: Error vector (Mx1)
    int M,         // Number of rows in J
    int N          // Number of columns in J
) {
    __shared__ float shared_J[32][32]; // Adjust size as needed

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        // Load J into shared memory
        shared_J[threadIdx.y][threadIdx.x] = J[row * N + col];
        __syncthreads();

        float sum_JtJ = 0.0f;
        float sum_JtE = 0.0f;

        for (int k = 0; k < M; ++k) {
            if (row < M && k < M) {
                sum_JtJ += shared_J[threadIdx.y][k] * shared_J[threadIdx.x][k];
            }
            if (col < N && k < M) {
                sum_JtE += shared_J[k][threadIdx.x] * E[k];
            }
        }

        // Accumulate results in global memory
        atomicAdd(&JtJ[row * N + col], sum_JtJ);
        atomicAdd(&JtE[col], sum_JtE);
    }
}
