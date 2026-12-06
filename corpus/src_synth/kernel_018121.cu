// task: Compute image patch for descriptor extraction (half, 32x32 window, bilinear interpolation)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float interpolate(float top_left, float top_right, float bottom_left, float bottom_right, float x, float y) {
    float x_diff = x - floorf(x);
    float y_diff = y - floorf(y);
    return (1.0f - x_diff) * (1.0f - y_diff) * top_left + 
           x_diff * (1.0f - y_diff) * top_right + 
           (1.0f - x_diff) * y_diff * bottom_left + 
           x_diff * y_diff * bottom_right;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, int patch_size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    for (int i = 0; i < patch_size; ++i) {
        for (int j = 0; j < patch_size; ++j) {
            int x = idx * stride + j;
            int y = idy * stride + i;

            if (x >= width || y >= height) {
                output[idx * patch_size * stride + idy * patch_size + i * stride + j] = 0.0f;
            } else {
                float x_f = x + 0.5f;
                float y_f = y + 0.5f;

                int x_floor = floorf(x_f);
                int y_floor = floorf(y_f);

                float top_left = input[(y_floor * width + x_floor) * stride];
                float top_right = input[(y_floor * width + (x_floor + 1)) * stride];
                float bottom_left = input[((y_floor + 1) * width + x_floor) * stride];
                float bottom_right = input[((y_floor + 1) * width + (x_floor + 1)) * stride];

                output[idx * patch_size * stride + idy * patch_size + i * stride + j + 1] = interpolate(top_left, top_right, bottom_left, bottom_right, x_f - x_floor, y_f - y_floor); // Out-of-bounds write
            }
        }
    }
}
