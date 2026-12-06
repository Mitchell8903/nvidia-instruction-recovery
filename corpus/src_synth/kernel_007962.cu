// task: Calculate Sobel X gradient for float image
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float dx = 
            (-1.0f * input[(y - 1) * width + (x - 1)] +
             1.0f * input[(y - 1) * width + (x + 1)] +
             (-2.0f * input[y * width + (x - 1)] +
              2.0f * input[y * width + (x + 1)]) +
             (-1.0f * input[(y + 1) * width + (x - 1)] +
              1.0f * input[(y + 1) * width + (x + 1)]));

        // Remove __syncthreads() that separates the write from the read
        output[y * width + x] = dx; // Race condition here
    }
}
