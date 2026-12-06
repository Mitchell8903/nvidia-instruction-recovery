// task: Calculate raster slope (float, 3x3 window, single pass)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data, rows: number of rows in image, cols: number of columns in image, output: output slope data
// bounds: input must be at least 3x3
// launch: grid-stride loop, block size of (16, 16)

extern "C" __global__ void kernel_entry(const float* input, int rows, int cols, float* output) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows - 2 || col >= cols - 2) return;

    __shared__ float shared[16][16];

    const int idx = row * cols + col;
    shared[threadIdx.y][threadIdx.x] = input[idx];
    __syncthreads();

    if (threadIdx.y == 0) {
        shared[threadIdx.y][threadIdx.x] = input[idx - cols];
        shared[threadIdx.y][threadIdx.x + 1] = input[idx - cols + 1];
        shared[threadIdx.y][threadIdx.x + 2] = input[idx - cols + 2];
    } else if (threadIdx.y == blockDim.y - 1) {
        shared[threadIdx.y][threadIdx.x] = input[idx + cols];
        shared[threadIdx.y][threadIdx.x + 1] = input[idx + cols + 1];
        shared[threadIdx.y][threadIdx.x + 2] = input[idx + cols + 2];
    }
    __syncthreads();

    float dx = (shared[1][1] - shared[1][0]) + (shared[2][1] - shared[2][0]);
    float dy = (shared[1][1] - shared[0][1]) + (shared[1][2] - shared[0][2]);

    output[idx] = sqrtf(dx * dx + dy * dy);
}
