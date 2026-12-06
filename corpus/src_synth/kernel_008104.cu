// task: Apply 3x3 Gaussian blur to half image using __hmul2 for improved performance
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int width, 
    int height) {
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height) return;

    __shared__ float sdata[3][3];

    // Load data into shared memory
    const int sx = x < width - 1 ? x : width - 2;
    const int sy = y < height - 1 ? y : height - 2;
    for (int i = 0; i < 3; ++i) {
        sdata[i][0] = input[(sy + i) * width + sx];
        sdata[i][1] = input[(sy + i) * width + sx + 1];
        if (x < width - 2) {
            sdata[i][2] = input[(sy + i) * width + sx + 2];
        } else {
            sdata[i][2] = input[(sy + i) * width + sx + 1];
        }
    }

    // Move syncthreads before read phase
    __syncthreads();

    // Apply Gaussian blur
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += sdata[i + 1][j + 1] * 1.0f / 9.0f;
        }
    }

    output[y * width / 2 + x] = sum;
}
