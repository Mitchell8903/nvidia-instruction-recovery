// task: Image up-sampling 2x2 (float32, bilinear interpolation, texture memory)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float bilinear_interpolate(float* texel00, float* texel10, float* texel01, float* texel11, float u, float v) {
    return (1.0f - u) * ((1.0f - v) * *texel00 + v * *texel01) + u * ((1.0f - v) * *texel10 + v * *texel11);
}

extern "C" __global__ void kernel_entry(float* input_image_data, float* output_image_data, int input_width, int input_height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= static_cast<long long>(input_width * 2) || y >= static_cast<long long>(input_height * 2)) {
        return;
    }

    int input_x = x / 2;
    int input_y = y / 2;
    float u = static_cast<float>(x % 2);
    float v = static_cast<float>(y % 2);

    float* texel00 = &input_image_data[(input_y * input_width + input_x) * 4];
    float* texel10 = &input_image_data[((input_y * input_width + input_x + 1) % input_width) * 4];
    float* texel01 = &input_image_data[((input_y + 1) * input_width + input_x) * 4];
    float* texel11 = &input_image_data[(((input_y + 1) * input_width + input_x + 1) % input_width) * 4];

    float interpolated_r = bilinear_interpolate(texel00, texel10, texel01, texel11, u, v);
    float interpolated_g = bilinear_interpolate(texel00 + 1, texel10 + 1, texel01 + 1, texel11 + 1, u, v);
    float interpolated_b = bilinear_interpolate(texel00 + 2, texel10 + 2, texel01 + 2, texel11 + 2, u, v);

    output_image_data[(y * input_width * 2 + x) * 4] = interpolated_r;
    output_image_data[(y * input_width * 2 + x) * 4 + 1] = interpolated_g;
    output_image_data[(y * input_width * 2 + x) * 4 + 2] = interpolated_b;

    // Inject out-of-bounds write
    output_image_data[(y * input_width * 2 + x) * 4 + 3] = interpolated_r; // Writing to the next float element
}
