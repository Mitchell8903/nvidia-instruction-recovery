// task: Image resizing using nearest neighbor interpolation
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_img: input image data as 2D array of floats
//        output_img: output image data as 2D array of floats
//        in_width: width of input image (int)
//        in_height: height of input image (int)
//        out_width: width of output image (int)
//        out_height: height of output image (int)
// bounds: 0 <= x < in_width and 0 <= y < in_height
// launch: grid size (out_height, out_width), block size (1, 1)

__device__ float interpolate(float* img, int width, int height, float x, float y) {
    int ix = __float2int_rn(x);
    int iy = __float2int_rn(y);

    if (ix < 0 || ix >= width || iy < 0 || iy >= height) {
        return 0.0f; // Out of bounds
    }

    return img[iy * width + ix];
}

extern "C" __global__ void kernel_entry(float* input_img, float* output_img, int in_width, int in_height, int out_width, int out_height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) {
        return;
    }

    float scale_x = static_cast<float>(in_width) / out_width;
    float scale_y = static_cast<float>(in_height) / out_height;

    float input_x = x * scale_x;
    float input_y = y * scale_y;

    output_img[y * out_width + x] = interpolate(input_img, in_width, in_height, input_x - 1.0f, input_y); // Out-of-bounds write
}
