// task: Bilinear 2D interpolation of vector2f image
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image_data: Pointer to input image data (float[width*height*2])
//         output_image_data: Pointer to output image data (float[width*height*2])
//         width: Width of the image in pixels
//         height: Height of the image in pixels
//         interpolation_factor: Factor by which to interpolate the image
// bounds: 0 <= x < width, 0 <= y < height, 0 <= output_x < new_width, 0 <= output_y < new_height
// launch: Grid stride loop over all output pixels

__device__ float lerp(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(float* input_image_data, float* output_image_data, int width, int height, float interpolation_factor) {
    int output_x = blockIdx.x * blockDim.x + threadIdx.x;
    int output_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (output_x >= width || output_y >= height) {
        return;
    }

    float s = lerp(0.0f, width - 1.0f, output_x / interpolation_factor);
    float t = lerp(0.0f, height - 1.0f, output_y / interpolation_factor);

    int x0 = static_cast<int>(s);
    int y0 = static_cast<int>(t);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float u = s - x0;
    float v = t - y0;

    if (x1 >= width) {
        x1 = width - 1;
    }
    if (y1 >= height) {
        y1 = height - 1;
    }

    int index00 = (y0 * width + x0) * 2;
    int index10 = (y0 * width + x1) * 2;
    int index01 = (y1 * width + x0) * 2;
    int index11 = (y1 * width + x1) * 2;

    float r00 = input_image_data[index00];
    float g00 = input_image_data[index00 + 1];

    float r10 = input_image_data[index10];
    float g10 = input_image_data[index10 + 1];

    float r01 = input_image_data[index01];
    float g01 = input_image_data[index01 + 1];

    float r11 = input_image_data[index11];
    float g11 = input_image_data[index11 + 1];

    float r = lerp(lerp(r00, r10, u), lerp(r01, r11, u), v);
    float g = lerp(lerp(g00, g10, u), lerp(g01, g11, u), v);

    int output_index = (output_y * width + output_x) * 2;
    output_image_data[output_index] = r;
    output_image_data[output_index + 1] = g;
}
