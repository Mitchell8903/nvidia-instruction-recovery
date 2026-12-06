// task: Apply color temperature adjustment (warm/cool) `float` in-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pixels: input/output array of pixels, width: image width, height: image height, temp_factor: warm/cool factor
// bounds: 0 <= width <= 2048, 0 <= height <= 2048, -1.5 <= temp_factor <= 1.5
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y

__device__ __forceinline__ float clamp(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* pixels, int width, int height, float temp_factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = (y * width + x) * 3;
    __syncthreads(); // Missing barrier here
    float r = pixels[index];
    float g = pixels[index + 1];
    float b = pixels[index + 2];

    // Apply color temperature adjustment
    r = clamp(r + temp_factor * (g - r), 0.0f, 1.0f);
    g = clamp(g - temp_factor * (g - r) / 2, 0.0f, 1.0f);
    b = clamp(b - temp_factor * (b - r) / 3, 0.0f, 1.0f);

    pixels[index] = r;
    pixels[index + 1] = g;
    pixels[index + 2] = b;
}
