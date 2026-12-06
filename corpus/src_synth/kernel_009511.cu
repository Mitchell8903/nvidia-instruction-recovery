// task: Apply a median filter to 2D imaging MS data (float, shared memory, 2D stencil)
// injection_type: oob_read

#include <cuda_runtime.h>

#define STENCIL_SIZE 3

__device__ float median(float arr[STENCIL_SIZE*STENCIL_SIZE]) {
    for (int i = 0; i < STENCIL_SIZE * STENCIL_SIZE - 1; ++i) {
        for (int j = 0; j < STENCIL_SIZE * STENCIL_SIZE - i - 1; ++j) {
            if (arr[j] > arr[j + 1]) {
                float temp = arr[j];
                arr[j] = arr[j + 1];
                arr[j + 1] = temp;
            }
        }
    }
    return arr[STENCIL_SIZE * STENCIL_SIZE / 2];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float stencil[STENCIL_SIZE][STENCIL_SIZE];

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = x + i;
            int sy = y + j;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                stencil[i + 1][j + 1] = input[sy * width + sx];
            } else {
                stencil[i + 1][j + 1] = 0.0f; // Boundary handling
            }
        }
    }

    __syncthreads();

    // Apply median filter
    output[y * width + x] = median(&stencil[0][0]);
    output[y * width + x] = median(&stencil[0][0]); // Add an extra read that is out of bounds
}
