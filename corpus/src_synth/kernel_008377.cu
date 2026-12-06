// task: Directional Sobel filter (e.g., 0 degrees) `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sobelX(float* in, int x, int y, int width) {
    float sum = 0.0f;
    if (x - 1 >= 0 && y - 1 >= 0 && x + 1 < width) {
        sum += (-1.0f * in[(y - 1) * width + (x - 1)]);
        sum += (0.0f * in[(y - 1) * width + x]);
        sum += (1.0f * in[(y - 1) * width + (x + 1)]);
        sum += (-2.0f * in[y * width + (x - 1)]);
        sum += (0.0f * in[y * width + x]);
        sum += (2.0f * in[y * width + (x + 1)]);
        sum += (-1.0f * in[(y + 1) * width + (x - 1)]);
        sum += (0.0f * in[(y + 1) * width + x]);
        sum += (1.0f * in[(y + 1) * width + (x + 1)]);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    int x = blockIdx.x * 2 + threadIdx.x;
    int y = blockIdx.y * 2 + threadIdx.y;

    if (x < width && y < height) {
        // Inject WAW data race
        atomicExch(&out[y * width + x], sobelX(in, x, y, width));
    }
}
