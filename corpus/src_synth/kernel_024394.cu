// task: Bilinear 2D image interpolation with linear extrapolation at boundaries (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ input,
    int width_in, int height_in,
    float scale_x, float scale_y,
    float* __restrict__ output,
    int width_out, int height_out) {

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width_out || y >= height_out) {
        return;
    }

    const float scaled_x = x / scale_x;
    const float scaled_y = y / scale_y;

    const int xi = floorf(scaled_x);
    const int yi = floorf(scaled_y);

    const float fx = scaled_x - xi;
    const float fy = scaled_y - yi;

    float top_left, top_right, bottom_left, bottom_right;
    if (xi >= 0 && xi < width_in - 1 && yi >= 0 && yi < height_in) {
        top_left = input[(yi * width_in + xi)];
        top_right = input[(yi * width_in + xi + 1)];
        bottom_left = input[((yi + 1) * width_in + xi)];
        bottom_right = input[((yi + 1) * width_in + xi + 1)];
    } else {
        // Linear extrapolation at boundaries
        if (xi < 0) {
            top_left = 2.0f * input[0] - input[-xi];
            top_right = 2.0f * input[0] - input[-xi + 1];
        } else if (xi >= width_in - 1) {
            top_left = 2.0f * input[(width_in - 1)] - input[width_in - xi - 1];
            top_right = 2.0f * input[(width_in - 1)] - input[width_in - xi - 2];
        } else if (yi < 0) {
            bottom_left = 2.0f * input[0] - input[-yi * width_in + xi];
            bottom_right = 2.0f * input[0] - input[-yi * width_in + xi + 1];
        } else if (yi >= height_in - 1) {
            bottom_left = 2.0f * input[(height_in - 1) * width_in] - input[(height_in - 1) * width_in - yi * width_in + xi];
            bottom_right = 2.0f * input[(height_in - 1) * width_in] - input[(height_in - 1) * width_in - yi * width_in + xi + 1];
        } else {
            top_left = input[0];
            top_right = input[0];
            bottom_left = input[0];
            bottom_right = input[0];
        }
    }

    // Introduce OOB write
    output[y * width_out + x] = (
        (1.0f - fx) * ((1.0f - fy) * top_left + fy * bottom_left) +
        fx * ((1.0f - fy) * top_right + fy * bottom_right)
    );
}
