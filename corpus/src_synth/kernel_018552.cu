// task: Transpose a 2D matrix (float, out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float read_global(float* data, int row, int col, int width) {
    return data[row * width + col];
}

__device__ void write_global(float* data, int row, int col, int width, float value) {
    data[row * width + col] = value;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        write_global(out, col, row, rows, read_global(in, row, col, cols));
    }
}
