// task: Perform bilinear interpolation on feature maps (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    int width,
    int height,
    float x,
    float y,
    float* output
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int xi = static_cast<int>(x);
    int yi = static_cast<int>(y);
    float u = x - xi;
    float v = y - yi;

    if (xi < 0 || xi >= width - 1 || yi < 0 || yi >= height - 1) {
        output[idx] = 0.0f; // Boundary check
        return;
    }

    float top_left = input[yi * width + xi];
    float top_right = input[yi * width + (xi + 1)];
    float bottom_left = input[(yi + 1) * width + xi]; // Out-of-bounds read here
    float bottom_right = input[(yi + 1) * width + (xi + 1)];

    float interpolated_value = 
        (1.0f - u) * ((1.0f - v) * top_left + v * bottom_left) +
        u * ((1.0f - v) * top_right + v * bottom_right);

    output[idx] = interpolated_value;
}
