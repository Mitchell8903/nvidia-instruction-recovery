// task: Transpose 2D matrix, shared memory tiling, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data (input matrix data), dst_data (output matrix data), rows (number of rows in input matrix), cols (number of columns in input matrix)
// bounds: rows and cols are positive integers
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols

__device__ void transpose_tile(float* src_data, float* dst_data, int rows, int cols) {
    __shared__ float tile[16][16];
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < rows && col < cols) {
        tile[threadIdx.y][threadIdx.x] = src_data[row * cols + col];
    }
    // Removed __syncthreads() here
    if (col < rows && row < cols) {
        dst_data[col * rows + row] = tile[threadIdx.x][threadIdx.y];
    }
}

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int rows, int cols) {
    transpose_tile(src_data, dst_data, rows, cols);
}
