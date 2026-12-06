// task: JFA finalization for a small region to true Euclidean distance (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dst: destination array, src: source array, width: width of the region, height: height of the region
// bounds: 0 <= dst[i] <= 1, 0 <= src[i] <= 1, width > 0, height > 0
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

__device__ float euclidean_distance(float a, float b) {
    return sqrtf(a * a + b * b);
}

extern "C" __global__ void kernel_entry(float* dst, const float* src, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    dst[idx] = euclidean_distance(src[idx], 1.0f);
}
