// task: Max pooling with shared memory, 2x2 kernel, float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - pointer to the input data (float)
// bounds: input_data is a 2D array of size width x height, width and height are multiples of 2
// launch: blockDim.x = blockDim.y = 16, gridDim.x * blockDim.x = width / 2, gridDim.y * blockDim.y = height / 2

__device__ float max2(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int width, int height) {
    __shared__ float shared_data[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for global memory access
    if (row < height && col < width) {
        shared_data[threadIdx.y][threadIdx.x] = input_data[row * width + col];
        __syncthreads();
        
        // Perform max pooling with 2x2 kernel
        if (threadIdx.y < 14 && threadIdx.x < 14) {
            output_data[(row / 2) * (width / 2) + (col / 2)] = max2(max2(shared_data[threadIdx.y][threadIdx.x], shared_data[threadIdx.y + 1][threadIdx.x]), 
                                                                   max2(shared_data[threadIdx.y][threadIdx.x + 1], shared_data[threadIdx.y + 1][threadIdx.x + 1]));
        }
    }

    // Introduce out-of-bounds read
    float out_of_bounds = shared_data[15][15];
}
