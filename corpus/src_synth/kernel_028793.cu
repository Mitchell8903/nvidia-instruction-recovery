// task: Raster focal variance (float, 3x3 window, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input image data, width - image width, height - image height
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float variance(float a, float b, float c, float d, float e, float f, float g, float h, float i) {
    float mean = (a + b + c + d + e + f + g + h + i) / 9.0f;
    return ((a - mean) * (a - mean) + (b - mean) * (b - mean) + (c - mean) * (c - mean) +
            (d - mean) * (d - mean) + (e - mean) * (e - mean) + (f - mean) * (f - mean) +
            (g - mean) * (g - mean) + (h - mean) * (h - mean) + (i - mean) * (i - mean)) / 9.0f;
}

extern "C" __global__ void kernel_entry(float* data, int width, int height, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float a = (x > 0 && y > 0) ? data[(y - 1) * width + x - 1] : 0.0f;
        float b = (y > 0) ? data[(y - 1) * width + x] : 0.0f;
        float c = (x < width - 1 && y > 0) ? data[(y - 1) * width + x + 1] : 0.0f;
        float d = (x > 0) ? data[y * width + x - 1] : 0.0f;
        float e = data[y * width + x]; // Moved the read from here
        float f = (x < width - 1) ? data[y * width + x + 1] : 0.0f;
        float g = (x > 0 && y < height - 1) ? data[(y + 1) * width + x - 1] : 0.0f;
        float h = (y < height - 1) ? data[(y + 1) * width + x] : 0.0f;
        float i = (x < width - 1 && y < height - 1) ? data[(y + 1) * width + x + 1] : 0.0f;

        output[y * width + x] = variance(a, b, c, d, e, f, g, h, i);
    }
}
