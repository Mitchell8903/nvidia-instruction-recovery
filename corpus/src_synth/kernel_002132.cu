// task: Compute 2D batched out-of-place double2 FFT (row-column)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input 2D batched double2 array, B - output 2D batched double2 array
// bounds: A and B are of size [batchSize][height][width], height is multiple of blockDim.y, width is multiple of blockDim.x
// launch: gridSize = ((width + blockDim.x - 1) / blockDim.x) x ((height + blockDim.y - 1) / blockDim.y) x batchSize

extern "C" __global__ void kernel_entry(double2* A, double2* B, int width, int height, int batchSize) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bz = blockIdx.z;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int row = by * blockDim.y + ty;
    const int col = bx * blockDim.x + tx;

    if (row < height && col < width) {
        // Removed __syncthreads() here to introduce a raw data race
        B[bz * height * width + row * width + col] = A[bz * height * width + row * width + col];
    }
}
