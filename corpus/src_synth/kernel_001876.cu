// task: Matrix fill with a scalar value for half precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* matrix - Pointer to the matrix in global memory.
// bounds: *matrix points to a valid memory location, width and height are positive integers.
// launch: Grid size of (width/16 + 1) x (height/16 + 1), block size of 16x16.

__device__ void fillWithScalar(float* matrix, int width, int height, float value) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        matrix[row * width + col] = value;
    }
}

extern "C" __global__ void kernel_entry(float* matrix, int width, int height, float value) {
    fillWithScalar(matrix, width, height, value);
}
