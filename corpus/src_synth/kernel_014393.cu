// task: 2D inverse Bior2.4 DWT column-wise on float data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x[input data], y[output data], N[number of rows], M[number of columns]
// bounds: 0 <= i < N, 0 <= j < M
// launch: (N/32 + 1) * ((M+15)/16), 1, 1

__device__ float biorthogonal_2_4(float a, float b, float c, float d) {
    return 0.7071f * (a - d) + 0.7071f * (c + d);
}

extern "C" __global__ void kernel_entry(float* x, float* y, int N, int M) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= N || col >= M) return;

    // Load data
    __shared__ float s_x[32][16];
    s_x[threadIdx.x][threadIdx.y] = x[row * M + col];

    int k = 0;
    while (k < 16) {
        if (col + k >= M) break;

        // Apply inverse DWT column-wise
        float a = s_x[threadIdx.x][threadIdx.y + k];
        float b = s_x[threadIdx.x][threadIdx.y + k + 8];
        float c = s_x[threadIdx.x][threadIdx.y + (k + N) % 16];
        float d = s_x[threadIdx.x][threadIdx.y + ((k + N) % 16) + 8];

        float result = biorthogonal_2_4(a, b, c, d);
        
        // Swap the order of read and write
        y[row * M + col + k] = result; // Removed __syncthreads()
        k += blockDim.y;
    }
}
