// task: Windowed sum of Ix_squared (float, 3x3 window, cooperative groups)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculateIxSquared(float* data, int x, int y, int width) {
    float sum = 0.0f;
    for (int iy = -1; iy <= 1; ++iy) {
        for (int ix = -1; ix <= 1; ++ix) {
            int px = x + ix;
            int py = y + iy;
            if (px >= 0 && px < width) {
                sum += data[py * width + px] * data[py * width + px];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float result = calculateIxSquared(input, x, y, width);
        // Removed __syncthreads() here to introduce WAR race
        output[y * width + x] = result;
    }
}
