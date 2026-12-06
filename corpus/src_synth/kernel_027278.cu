// task: Apply lifting scheme for 2D Forward LeGall 5/3 Wavelet Transform (int, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input:  Input 2D array of integers
// bounds: rows and cols are power of two, > 0
// launch: gridDim.x = rows / blockDim.y, gridDim.y = cols / blockDim.x

__device__ void forward_le_gall_5_3(int* input, int rows, int cols) {
    __shared__ int shared[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (row < rows && col < cols) {
        shared[threadIdx.y][threadIdx.x] = input[row * cols + col];
    } else {
        shared[threadIdx.y][threadIdx.x] = 0;
    }

    // Perform the first lifting step
    if (threadIdx.y == 0) {
        shared[threadIdx.y][threadIdx.x] += (shared[1][threadIdx.x] + shared[2][threadIdx.x]) / 4;
    } else if (threadIdx.y == rows - 1) {
        shared[threadIdx.y][threadIdx.x] -= (shared[rows - 3][threadIdx.x] + shared[rows - 2][threadIdx.x]) / 4;
    }

    // Perform the second lifting step
    if (threadIdx.x == 0) {
        shared[threadIdx.y][threadIdx.x] += (shared[threadIdx.y][1] + shared[threadIdx.y][2]) / 4;
    } else if (threadIdx.x == cols - 1) {
        shared[threadIdx.y][threadIdx.x] -= (shared[threadIdx.y][cols - 3] + shared[threadIdx.y][cols - 2]) / 4;
    }

    // Store the result back to global memory
    if (row < rows && col < cols) {
        input[row * cols + col] = shared[threadIdx.y][threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(int* input, int rows, int cols) {
    forward_le_gall_5_3(input, rows, cols);
}
