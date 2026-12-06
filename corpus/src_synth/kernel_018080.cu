// task: Fused gradient magnitude and direction (float32, global memory, from image)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image: input float32 image data, width: width of the image, height: height of the image, output_magnitude: output gradient magnitude array, output_direction: output gradient direction array
// bounds: width > 0, height > 0, output_magnitude and output_direction are properly allocated to hold width * height elements
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y

__device__ float magnitude(float dx, float dy) {
    return sqrtf(dx * dx + dy * dy);
}

__device__ float direction(float dx, float dy) {
    if (dx == 0.0f && dy == 0.0f) return 0.0f;
    if (dy > 0.0f) return atan2f(dy, dx);
    else return atan2f(360.0f + dy, dx); // Adjust for negative y values
}

extern "C" __global__ void kernel_entry(float* input_image, int width, int height, float* output_magnitude, float* output_direction) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float dx = 0.0f, dy = 0.0f;

    if (idx > 0 && idx < width - 1) dx = input_image[(idy * width + idx) << 2] - input_image[((idy * width + idx) << 2) - 4];
    if (idy > 0 && idy < height - 1) dy = input_image[(idy * width + idx) << 2] - input_image[((idy * width + idx) << 2) - (width << 2)];

    output_magnitude[idy * width + idx] = magnitude(dx, dy);
    output_direction[idy * width + idx] = direction(dx, dy);
}
