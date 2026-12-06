// task: Calculate image gradient magnitude and orientation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float calculate_gradient_magnitude(float gx, float gy) {
    return sqrtf(gx * gx + gy * gy);
}

__device__ float calculate_gradient_orientation(float gx, float gy) {
    return atan2f(gy, gx);
}

extern "C" __global__ void kernel_entry(
    float* output_magnitude,
    float* output_orientation,
    const float* input_image,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float gx = 0.0f, gy = 0.0f;

    // Sobel operator
    if (y > 0 && y < height - 1) {
        gx += input_image[idx - width] * -1.0f;
        gx += input_image[idx + width] * 1.0f;
        gx += input_image[idx - width + 1] * -2.0f;
        gx += input_image[idx + width + 1] * 2.0f;

        gy += input_image[idx - 1] * -1.0f;
        gy += input_image[idx + 1] * 1.0f;
        gy += input_image[idx - width - 1] * -2.0f;
        gy += input_image[idx + width + 1] * 2.0f;
    }

    __syncthreads(); // Add synchronization barrier here

    output_magnitude[idx] = calculate_gradient_magnitude(gx, gy);
    output_orientation[idx] = calculate_gradient_orientation(gx, gy);
}
