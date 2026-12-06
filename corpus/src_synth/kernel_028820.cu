// task: Raster bilinear resampling (float, global memory, downsampling)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image: input image data, width: input image width, height: input image height, output_image: output image data, out_width: output image width, out_height: output image height
// bounds: input_image is not null, 0 < width <= 1e9, 0 < height <= 1e9, output_image is not null, 0 < out_width <= 1e9, 0 < out_height <= 1e9
// launch: gridDim.x * blockDim.x >= out_width, gridDim.y * blockDim.y >= out_height

__device__ float interpolate(float a, float b, float t) {
    return (1 - t) * a + t * b;
}

extern "C" __global__ void kernel_entry(
    const float* input_image,
    int width,
    int height,
    float* output_image,
    int out_width,
    int out_height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) {
        return;
    }

    float src_x = static_cast<float>(x) * width / out_width;
    float src_y = static_cast<float>(y) * height / out_height;
    int x1 = static_cast<int>(src_x);
    int y1 = static_cast<int>(src_y);
    int x2 = min(x1 + 1, width - 1);
    int y2 = min(y1 + 1, height - 1);

    float t_x = src_x - x1;
    float t_y = src_y - y1;

    output_image[y * out_width + x] = interpolate(
        interpolate(input_image[y1 * width + x1], input_image[y1 * width + x2], t_x),
        interpolate(input_image[y2 * width + x1], input_image[y2 * width + x2], t_x),
        t_y
    );
}
