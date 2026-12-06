// task: Filter accumulated pixel samples with a box filter (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input float array, dst: output float array, width: image width, height: image height, radius: box filter radius
// bounds: src and dst must be at least (width * height) elements long, width and height must be positive, radius must be non-negative
// launch: gridDim.x = (width + 2*radius - 1) / blockDim.x, gridDim.y = (height + 2*radius - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float *src, float *dst, int width, int height, int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            const int px = x + i;
            const int py = y + j;
            if (px >= 0 && px < width && py >= 0 && py < height) {
                sum += src[py * width + px];
            }
        }
    }

    // Inject WAW data race by removing atomicAdd and replacing with a plain write
    dst[y * width + x] = sum / ((2 * radius + 1) * (2 * radius + 1));
}
