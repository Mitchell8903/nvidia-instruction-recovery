// task: Nearest neighbor 2D image interpolation for pixel-perfect integer scaling (float to float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data - input 2D image data, out_data - output 2D image data, scale_factor - scaling factor
// bounds: width and height are positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height, float scale_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int in_width = static_cast<int>(width / scale_factor);
        const int in_height = static_cast<int>(height / scale_factor);

        float u = x * scale_factor;
        float v = y * scale_factor;

        int i = static_cast<int>(u);
        int j = static_cast<int>(v);
        float ui = u - i;
        float vi = v - j;

        float a = in_data[(j * in_width + i) * 4];
        float b = in_data[(j * in_width + (i + 1)) * 4];
        float c = in_data[((j + 1) * in_width + i) * 4];
        float d = in_data[((j + 1) * in_width + (i + 1)) * 4];

        // WAW data race: multiple threads write to the same memory address without coordination
        out_data[(y * width + x) * 4] = a * (1 - ui) * (1 - vi);
        out_data[(y * width + x) * 4] += b * ui * (1 - vi);
        out_data[(y * width + x) * 4] += c * (1 - ui) * vi;
        out_data[(y * width + x) * 4] += d * ui * vi;
    }
}
