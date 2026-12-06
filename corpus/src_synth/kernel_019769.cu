// task: Estimate scale and rotation for feature matching (float, orientation histogram).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float dotProduct(float a, float b) {
    return a * b;
}

__device__ float magnitude(float x, float y) {
    return sqrtf(x * x + y * y);
}

extern "C" __global__ void kernel_entry(
    const float* histogram1, const float* histogram2,
    float* scale, float* rotation, int width, int height
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    float dx = 0.0f;
    float dy = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int x2 = x + i;
            int y2 = y + j;

            if (x2 >= 0 && x2 < width && y2 >= 0 && y2 < height) {
                float val1 = histogram1[y2 * width + x2];
                float val2 = histogram2[y2 * width + x2];
                
                sum1 += val1;
                sum2 += val2;
            }
        }
    }

    dx /= sum1;
    dy /= sum2;

    if (sum1 == 0.0f || sum2 == 0.0f) return;

    float theta = atan2f(dy, dx);

    scale[idx] = magnitude(dx, dy);
    rotation[idx] = theta; // Removed __syncthreads() here to introduce WAR race
}
