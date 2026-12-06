// task: Float 2D Image Warping using bilinear interpolation
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_img - input 2D image data, dst_img - output 2D image data, map_x - x coordinate mapping, map_y - y coordinate mapping
// bounds: src_img and dst_img are row-major, map_x and map_y have bounds [0, width-1] for x and [0, height-1] for y
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* src_img, float* dst_img, float* map_x, float* map_y, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float src_x = map_x[y * width + x];
    float src_y = map_y[y * width + x];

    int x0 = static_cast<int>(src_x);
    int y0 = static_cast<int>(src_y);
    int x1 = min(x0 + 2, width - 1); // Injected out-of-bounds read
    int y1 = min(y0 + 1, height - 1);

    float u = src_x - x0;
    float v = src_y - y0;

    float top_left = src_img[y0 * width + x0];
    float top_right = src_img[y0 * width + x1]; // Out-of-bounds access
    float bottom_left = src_img[y1 * width + x0];
    float bottom_right = src_img[y1 * width + x1];

    float interpolated_value = (1 - u) * ((1 - v) * top_left + v * bottom_left) + u * ((1 - v) * top_right + v * bottom_right);

    dst_img[y * width + x] = interpolated_value;
}
