// task: Windowed sum of Iy_squared (float, 5x5 window)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input float array
// bounds: data width must be at least 7 and height at least 7
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float windowed_sum(float* data, int x, int y, int width) {
    __shared__ float shared[5][5];
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Load data into shared memory with bounds checking
    if (x + tx <= 5 && y + ty < 5) {  // Removed bounds check for x
        shared[ty][tx] = data[(y + ty) * width + x + tx];
    } else {
        shared[ty][tx] = 0.0f;
    }

    __syncthreads();

    // Calculate windowed sum
    float sum = 0.0f;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            sum += shared[i][j];
        }
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* data, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = windowed_sum(data, x - 2, y - 2, width);
        output[y * width + x] = sum;
    }
}
