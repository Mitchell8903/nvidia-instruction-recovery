// task: Bilinear 2D image interpolation with output values normalized to [0, 1] range (float)
// injection_type: safe

// args:   input_data: float* - Input image data as a 2D array, width * height
// bounds: width and height are positive integers
// launch: grid size: (width+31)/32, block size: 32

#include <cuda_runtime.h>

__device__ float interpolate(float v00, float v01, float v10, float v11, float u, float v) {
    return (1 - u) * ((1 - v) * v00 + v * v01) + u * ((1 - v) * v10 + v * v11);
}

extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, int width, int height, int output_width, int output_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= output_width || y >= output_height) return;

    float u = (float)x / (output_width - 1);
    float v = (float)y / (output_height - 1);

    int x0 = floorf(u * (width - 1));
    int x1 = min(x0 + 1, width - 1);
    int y0 = floorf(v * (height - 1));
    int y1 = min(y0 + 1, height - 1);

    float v00 = input_data[y0 * width + x0];
    float v01 = input_data[y0 * width + x1];
    float v10 = input_data[y1 * width + x0];
    float v11 = input_data[y1 * width + x1];

    output_data[y * output_width + x] = fminf(fmaxf(interpolate(v00, v01, v10, v11, u - floorf(u), v - floorf(v)), 0.0f), 1.0f);
}
