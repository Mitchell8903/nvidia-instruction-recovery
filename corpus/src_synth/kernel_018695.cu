// task: Bounding box calculation for a labeled region (min/max x, y using `atomicMin`/`atomicMax`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void updateBounds(float& min_x, float& max_x, float& min_y, float& max_y, float x, float y) {
    // Injected non-atomic writes instead of atomic operations
    min_x = fminf(min_x, x);
    max_x = fmaxf(max_x, x);
    min_y = fminf(min_y, y);
    max_y = fmaxf(max_y, y);
}

extern "C" __global__ void kernel_entry(float* data, int width, int height, float& min_x, float& max_x, float& min_y, float& max_y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    const float value = data[idx];
    if (value > 0.5f) { // Assuming positive values indicate part of the region
        updateBounds(min_x, max_x, min_y, max_y, static_cast<float>(x), static_cast<float>(y));
    }
}
