// task: Bilinear 2D image interpolation with input from `__managed__` memory (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_data - pointer to source float image data, width - image width, height - image height, out_data - pointer to output float image data, out_width - output image width, out_height - output image height
// bounds: 0 <= x < width, 0 <= y < height, 0 <= u < out_width, 0 <= v < out_height
// launch: (out_width + 15) / 16 * (out_height + 15) / 16, min(32, 256 / out_width), min(32, 256 / out_height)
extern "C" __global__ void kernel_entry(float* src_data, int width, int height, float* out_data, int out_width, int out_height) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u >= out_width || v >= out_height) {
        return;
    }

    const float x = static_cast<float>(u);
    const float y = static_cast<float>(v);
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = min(x0 + 1, width); // Out of bounds read
    const int y1 = min(y0 + 1, height - 1);

    const float dx = x - x0;
    const float dy = y - y0;

    const float p00 = src_data[y0 * width + x0];
    const float p10 = src_data[y0 * width + x1]; // Out of bounds read
    const float p01 = src_data[y1 * width + x0];
    const float p11 = src_data[y1 * width + x1]; // Out of bounds read

    const float q0 = p00 * (1 - dx) + p10 * dx;
    const float q1 = p01 * (1 - dx) + p11 * dx;

    out_data[v * out_width + u] = q0 * (1 - dy) + q1 * dy;
}
