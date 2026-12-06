// task: Bilateral filter 7x7 (float, shared memory, cooperative groups)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height, radius: filter radius
// bounds: width > 0, height > 0, radius = 3 (fixed for 7x7 filter)
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x) {
    return exp(-x * x / 2.0f);
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, int radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float sum_weight = 0.0f;
    float sum_value = 0.0f;

    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            int nx = idx + x;
            int ny = idy + y;

            if (nx >= width || nx < 0 || ny >= height || ny < 0) continue;

            float weight = gaussian(x * x + y * y);
            sum_value += src[ny * width + nx] * weight; // Moved read before write
            sum_weight += weight;
        }
    }

    dst[idy * width + idx] = sum_value / sum_weight;
}
