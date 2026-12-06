// task: Multi-resolution image pyramid construction (one level upsample with blur)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height
// bounds: width and height are powers of 2, width > 1, height > 1
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16, gridDim.y = (height + 15) / 16, blockDim.y = 16

__device__ float interpolate(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(char* src, char* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float scale = 1.0f / 4.0f;
    const int src_x = (int)(x * scale);
    const int src_y = (int)(y * scale);

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int px = src_x + i;
            const int py = src_y + j;

            if (px >= 0 && px < width / 2 && py >= 0 && py < height / 2) {
                sum += ((float*)src)[(py * width / 2) + px] * 0.25f;
            }
        }
    }

    dst[(y * width) + x] = static_cast<char>(sum);
}
