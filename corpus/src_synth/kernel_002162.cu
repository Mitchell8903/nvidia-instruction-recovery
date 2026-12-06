// task: Perform 2D convolution of double arrays using FFT-based element-wise product
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input 2D array, B: filter 2D array, C: output 2D array
// bounds: A and B are square arrays of size N x N
// launch: (N+31)/32 * (N+31)/32, 1 block per pixel

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= N || idy >= N) return;

    double sum = 0.0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = idx + i, y = idy + j;
            if (x >= 0 && x < N && y >= 0 && y < N) {
                sum += A[y * N + x] * B[(i+1)*3 + (j+1)];
            }
        }
    }

    // Remove __syncthreads() here to introduce WAR data race
    C[idy * N + idx] = sum;  // Swap read and write phases
}
