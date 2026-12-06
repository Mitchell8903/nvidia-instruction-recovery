// task: Perform an in-place transpose of a 2D grid for FFT (float, shared memory tiling).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void transpose_row(float *data, int width, int i) {
    __shared__ float shared[32][32];
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Load data into shared memory
    if (tx < width && ty < 32) {
        shared[ty][tx] = data[i * width + tx]; // Change to i * width + tx instead of i * width + tx + 1
    }
    __syncthreads();

    // Transpose data in shared memory
    if (ty < width && tx < 32) {
        int new_index = ty + width * tx;
        data[new_index] = shared[tx][ty];
    }
}

extern "C" __global__ void kernel_entry(float *data, int width, int height) {
    for (int row = blockIdx.x; row < height; row += gridDim.x) {
        transpose_row(data, width, row);
    }
}
