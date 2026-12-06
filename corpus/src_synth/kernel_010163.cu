// task: Transpose a small matrix (double) in shared memory, for use in multi-asset simulation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input matrix, dest: output matrix, rows: number of rows, cols: number of columns
// bounds: rows and cols are positive integers, rows * cols <= 1024
// launch: grid size (rows/32+1) x (cols/32+1), block size 32x32

__device__ void transpose(double* src, double* dest, int rows, int cols) {
    __shared__ double shared[32][32];

    long long row = blockIdx.x * blockDim.y + threadIdx.y;
    long long col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        shared[threadIdx.y][threadIdx.x] = src[col * rows + row];
    }

    __syncthreads();

    if (col < rows && row < cols) {
        dest[row * cols + col] = shared[threadIdx.x][threadIdx.y]; // Removed atomic protection
    }
}

extern "C" __global__ void kernel_entry(double* src, double* dest, int rows, int cols) {
    transpose(src, dest, rows, cols);
}
