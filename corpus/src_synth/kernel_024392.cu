// task: Bilinear interpolation for image upscaling with specified kernel width (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   img_in: input image data, rows: input image height, cols: input image width, out_width: output image width
// bounds: rows > 0, cols > 0, out_width > 0
// launch: gridDim.x * blockDim.x >= out_width

__device__ float interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(const char* img_in, int rows, int cols, float* out_width, const float* kernel, int kernel_width) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= *out_width) return;

    float out_x = (float)x / (*out_width - 1);
    int x0 = (int)(out_x * cols);
    float t = out_x * cols - x0;

    float value = 0.0f;
    for (int i = 0; i < kernel_width; ++i) {
        if (x0 + i >= 0 && x0 + i < cols) {
            value += interpolate(img_in[(long long)x0 + i * rows], img_in[(long long)x0 + (i + 1) * rows], t) * kernel[i];
        }
    }

    out_width[x] = value; // Remove __syncthreads() or replace it with nothing
}
