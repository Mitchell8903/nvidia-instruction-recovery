// task: Apply 2D preconditioner step for an iterative solver using shared memory (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: pointer to the input matrix
// bounds: gridDim.x * blockDim.x <= width, gridDim.y * blockDim.y <= height
// launch: 2D launch configuration with equal x and y blocks

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float shared_data[16][16];

    if (row < height && col < width) {
        // Load data into shared memory
        shared_data[threadIdx.y][threadIdx.x] = data[row * width + col];
        __syncthreads();

        // Perform preconditioner step
        for (int i = 0; i < 16; ++i) {
            float sum = 0.0f;
            if (threadIdx.y + i < height && threadIdx.x < width) {
                sum += shared_data[threadIdx.y + i][threadIdx.x];
            }
            __syncthreads();
            if (threadIdx.y == 0 && threadIdx.x % 2 == 0) { // Divergence introduced here
                shared_data[i][threadIdx.x] = sum;
            }
        }

        // Write back to global memory
        data[row * width + col] = shared_data[threadIdx.y][threadIdx.x];
    }
}
