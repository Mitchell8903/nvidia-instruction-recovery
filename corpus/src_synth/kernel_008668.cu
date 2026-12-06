// task: Resize using texture memory with cubic filter (float)
// injection_type: waw_data_race

// args:   src_data: input image data, width: input width, height: input height, dst_data: output image data, out_width: output width, out_height: output height, scale_factor: scaling factor
// bounds: width and height must be positive, out_width and out_height must be positive
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int width, int height, int out_width, int out_height, float scale_factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < out_width && y < out_height) {
        float scaled_x = x / scale_factor;
        float scaled_y = y / scale_factor;

        float u = scaled_x - floor(scaled_x);
        float v = scaled_y - floor(scaled_y);

        int x0 = static_cast<int>(floor(scaled_x));
        int y0 = static_cast<int>(floor(scaled_y));
        int x1 = (x0 + 1 < width) ? x0 + 1 : x0;
        int y1 = (y0 + 1 < height) ? y0 + 1 : y0;

        float p00, p01, p10, p11;

        if ((x0 >= 0 && x0 < width) && (y0 >= 0 && y0 < height)) {
            p00 = src_data[y0 * width + x0];
        } else {
            p00 = 0.0f;
        }

        if ((x1 >= 0 && x1 < width) && (y0 >= 0 && y0 < height)) {
            p01 = src_data[y0 * width + x1];
        } else {
            p01 = 0.0f;
        }

        if ((x0 >= 0 && x0 < width) && (y1 >= 0 && y1 < height)) {
            p10 = src_data[y1 * width + x0];
        } else {
            p10 = 0.0f;
        }

        if ((x1 >= 0 && x1 < width) && (y1 >= 0 && y1 < height)) {
            p11 = src_data[y1 * width + x1];
        } else {
            p11 = 0.0f;
        }

        float q0 = (1 - u) * p00 + u * p10;
        float q1 = (1 - u) * p01 + u * p11;

        // Vulnerable line: removed atomic protection
        dst_data[y * out_width + x] = (1 - v) * q0 + v * q1;  // WAW race here
    }
}
