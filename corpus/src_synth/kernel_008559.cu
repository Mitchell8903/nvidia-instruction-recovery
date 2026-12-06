// task: Grayscale Box filter 3x3 (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int width,
    int height) {
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int px = x + i;
            int py = y + j;

            if (px >= 0 && px < width && py >= 0 && py < height) {
                sum += input[py * width + px];
            }
        }
    }

    __syncthreads(); // Remove this barrier

    output[y * width + x] = sum / 9.0f;
}
