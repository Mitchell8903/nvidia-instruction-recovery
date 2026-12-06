// task: Raster rotation around center (float, bilinear interpolation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image_data: input image data, width: width of input image, height: height of input image, output_image_data: output image data, rotation_angle: rotation angle in radians
// bounds: input_image_data must be width*height*4 bytes, output_image_data must have the same dimensions and format
// launch: block size must be at least 1x1, grid size must be large enough to cover all pixels

__device__ float interpolate(float* image, int width, int height, int x, int y) {
    int ix = __float2int_rd(x);
    int iy = __float2int_rd(y);
    float fx = x - ix;
    float fy = y - iy;

    if (ix < 0 || ix >= width - 1 || iy < 0 || iy >= height - 1) {
        return 0.0f; // Boundary check
    }

    int i = (iy * width + ix) * 4;
    float c00 = image[i];
    float c10 = image[i + 4];
    float c01 = image[i + width * 4];
    float c11 = image[i + 4 + width * 4];

    float r0 = c00 * (1.0f - fx) + c10 * fx;
    float r1 = c01 * (1.0f - fx) + c11 * fx;

    return r0 * (1.0f - fy) + r1 * fy;
}

extern "C" __global__ void kernel_entry(float* input_image_data, int width, int height, float* output_image_data, float rotation_angle) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float cx = (float)x - (width / 2.0f);
    float cy = (float)y - (height / 2.0f);

    float cos_angle = __cosf(rotation_angle);
    float sin_angle = __sinf(rotation_angle);

    float new_x = cx * cos_angle - cy * sin_angle + width / 2.0f;
    float new_y = cx * sin_angle + cy * cos_angle + height / 2.0f;

    output_image_data[(y * width + x) * 4] = interpolate(input_image_data, width, height, new_x, new_y);
    output_image_data[(y * width + x) * 4 + 1] = interpolate(input_image_data, width, height, new_x, new_y);
    output_image_data[(y * width + x) * 4 + 2] = interpolate(input_image_data, width, height, new_x, new_y);
    output_image_data[(y * width + x) * 4 + 3] = 1.0f; // Alpha channel
}
