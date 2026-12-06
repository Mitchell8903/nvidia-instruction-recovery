// task: Raster nearest neighbor resampling (float, global memory, downsampling)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width_in, int height_in, int width_out, int height_out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width_out || y >= height_out) return;

    const float scale_x = static_cast<float>(width_in - 1) / (width_out - 1);
    const float scale_y = static_cast<float>(height_in - 1) / (height_out - 1);

    const int x_in = static_cast<int>(x * scale_x);
    const int y_in = static_cast<int>(y * scale_y);

    const float frac_x = x * scale_x - x_in;
    const float frac_y = y * scale_y - y_in;

    // Out-of-bounds read
    const float top_left = input[y_in * width_in + x_in + 1]; // Shift index by +1

    const float top_right = input[y_in * width_in + x_in + 1];
    const float bottom_left = input[(y_in + 1) * width_in + x_in + 1];
    const float bottom_right = input[(y_in + 1) * width_in + x_in + 1];

    output[y * width_out + x] = top_left * (1 - frac_x) * (1 - frac_y) +
                              top_right * frac_x * (1 - frac_y) +
                              bottom_left * (1 - frac_x) * frac_y +
                              bottom_right * frac_x * frac_y;
}
