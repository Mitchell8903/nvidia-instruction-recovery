// task: 2D inverse Db2 DWT fused with pixel-wise subtraction (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ input, float* __restrict__ output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float result = input[idx];

    // Perform pixel-wise subtraction
    if (x > 0 && y > 0) {
        result -= input[(y - 1) * width + (x - 1)];
    }

    output[idx] = result;  // Non-atomic write causing WAW race
}
