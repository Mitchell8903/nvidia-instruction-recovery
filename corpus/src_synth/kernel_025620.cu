// task: Translate an image (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int width,
    int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = static_cast<int>(idx % width);
    int y = static_cast<int>(idx / width);

    // Bounds check for input access
    if (x < 0 || x >= width || y < 0 || y >= height) {
        output[idx] = 0.0f;
        return;
    }

    // Perform some operation on the pixel (example: thresholding)
    float pixel_value = input[idx];
    float threshold = 128.0f / 255.0f;

    // Introduce a RAW data race by removing the sync thread
    output[idx] = clamp(pixel_value > threshold ? 1.0f : 0.0f, 0.0f, 1.0f);
}
