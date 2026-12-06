// task: Windowed sum of IxIy product (float, 3x3 window)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float ix_iy_product(float ix, float iy) {
    return ix * iy;
}

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output,
    int width, 
    int height
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 1 && y < height - 1) {
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                long long idx = (y + i) * width + (x + j);
                // WAW race introduced here
                output[idx] = ix_iy_product(input[idx], input[idx]);
            }
        }
        output[y * width + x] = sum;
    }
}
