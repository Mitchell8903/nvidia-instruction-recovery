// task: 2D forward Db2 DWT for first level, column-wise (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define N 1024

// args:   input_data[N*N], output_data[N*N]
// bounds: input_data is valid at indices [0..N-1][0..N-1], output_data is valid at indices [0..N-1][0..N-1]
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y == 1

__device__ float low_pass(float a, float b) {
    return (a + b) / 2.0f;
}

__device__ float high_pass(float a, float b) {
    return (b - a) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    for (int col = 0; col < N; ++col) {
        int even_col = col & 1 ? col - 1 : col;
        int odd_col = col & 1 ? col : col - 1;

        float low_even = low_pass(input_data[row * N + even_col], input_data[row * N + odd_col]);
        // Removed __syncthreads() here to introduce WAR race
        output_data[row * N + col] = low_even;
    }
}
