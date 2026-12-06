// task: Bicubic 2D image interpolation with reflect-padding (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_image: float* input image data, width: int input image width, height: int input image height, output_image: float* output image data, out_width: int output image width, out_height: int output image height
// bounds: width > 0, height > 0, out_width > 0, out_height > 0
// launch: grid-stride loop over output pixels

__device__ float bicubic_interpolate(float* src_image, int width, int height, float x, float y) {
    int x_floor = __float2int_rd(x);
    int y_floor = __float2int_rd(y);
    float tx = x - x_floor;
    float ty = y - y_floor;

    float v[4];
    for (int i = 0; i < 4; ++i) {
        int ix = x_floor + i - 1;
        if (ix < 0) ix = 0;
        else if (ix >= width) ix = width - 1;

        float w0 = (ix == x_floor - 1) ? 2 * tx * tx * tx - 3 * tx * tx + 1 : ((ix == x_floor) || (ix == x_floor + 1)) ? -tx * tx * tx + 3 * tx * tx - 2 * tx + 1 : 0;
        float w1 = (ix == x_floor - 1) ? -2 * tx * tx * tx + 3 * tx * tx : ((ix == x_floor) || (ix == x_floor + 1)) ? tx * tx * tx - 2 * tx * tx + tx : 0;
        float w2 = (ix == x_floor - 1) ? tx * tx * tx - tx * tx : ((ix == x_floor) || (ix == x_floor + 1)) ? -tx * tx * tx + tx * tx : 0;
        float w3 = (ix == x_floor - 1) ? -tx * tx * tx : ((ix == x_floor) || (ix == x_floor + 1)) ? tx * tx * tx : 0;

        v[i] = w0 * src_image[y_floor * width + ix] + w1 * src_image[(y_floor + 1) * width + ix] +
               w2 * src_image[(y_floor + 2) * width + ix] + w3 * src_image[(y_floor + 3) * width + ix];
    }

    float h[4];
    for (int i = 0; i < 4; ++i) {
        int iy = y_floor + i - 1;
        if (iy < 0) iy = 0;
        else if (iy >= height) iy = height - 1;

        float w0 = (iy == y_floor - 1) ? 2 * ty * ty * ty - 3 * ty * ty + 1 : ((iy == y_floor) || (iy == y_floor + 1)) ? -ty * ty * ty + 3 * ty * ty - 2 * ty + 1 : 0;
        float w1 = (iy == y_floor - 1) ? -2 * ty * ty * ty + 3 * ty * ty : ((iy == y_floor) || (iy == y_floor + 1)) ? ty * ty * ty - 2 * ty * ty + tx : 0;
        float w2 = (iy == y_floor - 1) ? ty * ty * ty - ty * ty : ((iy == y_floor) || (iy == y_floor + 1)) ? -ty * ty * ty + ty * ty : 0;
        float w3 = (iy == y_floor - 1) ? -ty * ty * ty : ((iy == y_floor) || (iy == y_floor + 1)) ? ty * ty * ty : 0;

        h[i] = w0 * v[0] + w1 * v[1] + w2 * v[2] + w3 * v[3];
    }

    return h[1];
}

extern "C" __global__ void kernel_entry(float* src_image, int width, int height, float* output_image, int out_width, int out_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) return;

    float u = static_cast<float>(x);
    float v = static_cast<float>(y);

    output_image[y * out_width + x] = bicubic_interpolate(src_image, width, height, u, v);
}
