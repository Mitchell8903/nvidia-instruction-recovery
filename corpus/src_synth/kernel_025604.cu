// task: Transpose a matrix with shared memory tiling (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input matrix to transpose, output: Output transposed matrix, N: Number of rows in input matrix, M: Number of columns in input matrix
// bounds: N and M are positive integers
// launch: Grid stride loop with block size (16, 16)
extern "C" __global__ void kernel_entry(float* input, float* output, int N, int M) {
    const int tile_size = 16;
    const int row = blockIdx.y * tile_size + threadIdx.y;
    const int col = blockIdx.x * tile_size + threadIdx.x;

    __shared__ float shared_input[tile_size][tile_size];

    if (row < N && col < M) {
        shared_input[threadIdx.y][threadIdx.x] = input[row * M + col];
        // Removed the sync barrier here
        const int output_row = col;
        const int output_col = row;

        if (output_row < M && output_col < N) {
            output[output_row * N + output_col] = shared_input[threadIdx.y][threadIdx.x];
        }
    }
}
