// task: Compute image Laplacian (float, 3x3 kernel)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float laplacian(float* img, int w, int h, int x, int y) {
    if (x < 1 || x >= w - 1 || y < 1 || y >= h - 1) return 0.0f;
    
    float sum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            sum += img[(y + dy) * w + (x + dx)] * (-dx - dy);
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* output, float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        output[y * width + x] = laplacian(input, width, height, x, y);
    }
}
