// task: Perform 2D nearest-neighbor interpolation for satellite data remapping (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int width_in, int height_in, int width_out, int height_out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width_out || y >= height_out) return;

    const float src_x = (float)x * width_in / width_out;
    const float src_y = (float)y * height_in / height_out;

    const int x0 = static_cast<int>(src_x);
    const int y0 = static_cast<int>(src_y);
    const int x1 = min(x0 + 1, width_in); // Remove bounds check
    const int y1 = min(y0 + 1, height_in - 1);

    const float u = src_x - x0;
    const float v = src_y - y0;

    const float v00 = input[y0 * width_in + x0];
    const float v01 = input[y0 * width_in + x1]; // Write one past the end
    const float v10 = input[y1 * width_in + x0];
    const float v11 = input[y1 * width_in + x1];

    output[y * width_out + x] = (1 - u) * ((1 - v) * v00 + v * v10) + u * ((1 - v) * v01 + v * v11);
}
