// task: Bilinear interpolation for a single output pixel, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_image: pointer to input image data, float32 format, width: int, height: int, x: float, y: float
// bounds: 0 <= x < width - 1, 0 <= y < height - 1
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float interpolate(float* input_image, int width, int height, float x, float y) {
    int xi = static_cast<int>(x);
    int yi = static_cast<int>(y);

    float dx = x - xi;
    float dy = y - yi;

    // Bounds check
    if (xi < 0 || xi >= width - 1 || yi < 0 || yi >= height - 1) {
        return 0.0f; // Return zero for out-of-bounds access
    }

    int idx1 = (yi * width + xi);
    int idx2 = (yi * width + (xi + 1));
    int idx3 = ((yi + 1) * width + xi);
    int idx4 = ((yi + 1) * width + (xi + 1));

    float v1 = input_image[idx1];
    float v2 = input_image[idx2];
    float v3 = input_image[idx3];
    float v4 = input_image[idx4];

    float q1 = v1 + dx * (v2 - v1);
    float q2 = v3 + dx * (v4 - v3);

    return q1 + dy * (q2 - q1);
}

extern "C" __global__ void kernel_entry(float* input_image, int width, int height, float* output, float x, float y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < width * height) {
        float interpolated_value = interpolate(input_image, width, height, x + threadIdx.x / 256.0f, y + threadIdx.y / 256.0f);
        output[idx] = interpolated_value;
        __syncthreads(); // Divergent barrier
    }
}
