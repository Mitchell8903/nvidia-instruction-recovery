// task: Estimate Fundamental Matrix (7-point algorithm, float) from 7 matches (polynomial solver).
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define N 7

extern "C" __global__ void kernel_entry(
    const float* points1,
    const float* points2,
    float* F) {

    // Shared memory for input points and intermediate results
    __shared__ float shared_points1[N * 2];
    __shared__ float shared_points2[N * 2];

    int idx = threadIdx.x;
    if (idx < N * 2) {
        shared_points1[idx] = points1[idx];
        shared_points2[idx] = points2[idx];
    }
    __syncthreads();

    // Coefficients matrix for the polynomial system
    float A[N * N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            int idx1 = i * 2;
            int idx2 = j * 2;
            A[i * N + j] = shared_points1[idx1] * shared_points2[idx2] +
                          shared_points1[idx1 + 1] * shared_points2[idx2 + 1];
        }
    }

    // Right-hand side of the polynomial system
    float b[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        int idx1 = i * 2;
        b[i] = shared_points1[idx1 + 1] * shared_points2[N * 2] -
               shared_points1[idx1] * shared_points2[N * 2 + 1];
    }

    // Solve the linear system A * x = b
    float x[9] = {0};
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        x[i] = b[i] / A[N * i + i]; // Simplified for demonstration
    }

    // Store the Fundamental Matrix F in global memory
    int F_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (F_idx < 9) {
        F[F_idx] = x[F_idx]; // Non-atomic write to introduce WAW race
    }
}
