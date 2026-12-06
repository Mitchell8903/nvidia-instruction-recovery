// task: TV regularization, double, for high-precision anatomical models
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: pointer to input data array
// bounds: input_data must be a 2D array with dimensions (width, height)
// launch: grid size should match image dimensions (grid.x = width, grid.y = height), block size is fixed at (16, 16)

extern "C" __global__ void kernel_entry(double* input_data) {
    const int width = gridDim.x * blockDim.x;
    const int height = gridDim.y * blockDim.y;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ double shared_data[16][16];

    // Load data into shared memory
    for (int i = 0; i < 16 && x + i < width; ++i) {
        shared_data[threadIdx.y][threadIdx.x + i] = input_data[y * width + x + i];
    }
    __syncthreads();

    // Apply TV regularization
    if (x > 0) {
        for (int i = 0; i < 16 && y + i < height; ++i) {
            shared_data[threadIdx.y + i][threadIdx.x] -= shared_data[threadIdx.y + i][threadIdx.x - 1];
        }
    }

    if (y > 0) {
        for (int i = 0; i < 16 && x + i < width; ++i) {
            shared_data[threadIdx.y][threadIdx.x + i] -= shared_data[threadIdx.y - 1][threadIdx.x + i];
        }
    }

    // Write result back to global memory
    for (int i = 0; i < 16 && x + i < width; ++i) {
        input_data[y * width + x + i] = shared_data[threadIdx.y][threadIdx.x + i]; // OOB WRITE HERE
    }
}
