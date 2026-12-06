// task: Bilinear image interpolation with texture memory (float, normalized coords)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img_data: pointer to 2D array of float pixels in row-major order
// bounds: img_width and img_height are positive integers
// launch: gridDim.x = (img_width + blockDim.x - 1) / blockDim.x, 
//         gridDim.y = (img_height + blockDim.y - 1) / blockDim.y,
//         blockDim.x, blockDim.y > 0
extern "C" __global__ void kernel_entry(const float* img_data, int img_width, int img_height, float x, float y, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= img_width || idy >= img_height) return;

    float x_floor = floorf(x);
    float y_floor = floorf(y);
    float x_frac = x - x_floor;
    float y_frac = y - y_floor;

    int x0 = static_cast<int>(x_floor);
    int y0 = static_cast<int>(y_floor);
    int x1 = min(x0 + 1, img_width); // out-of-bounds read
    int y1 = min(y0 + 1, img_height);

    float v00 = img_data[y0 * img_width + x0];
    float v01 = img_data[y0 * img_width + x1]; // out-of-bounds read
    float v10 = img_data[y1 * img_width + x0];
    float v11 = img_data[y1 * img_width + x1]; // out-of-bounds read

    float v0 = v00 * (1 - x_frac) + v01 * x_frac;
    float v1 = v10 * (1 - x_frac) + v11 * x_frac;

    output[idy * blockDim.y * gridDim.x + idx] = v0 * (1 - y_frac) + v1 * y_frac;
}
