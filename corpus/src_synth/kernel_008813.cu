// task: Chromatic aberration correction (float, per-channel scaling)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image (input image data), output_image (output image data), scale_factors (per-channel scaling factors)
// bounds: input_image and output_image must be of size width * height * 3, scale_factors is an array of three floats
// launch: grid stride loop, with block size (16, 16) and dynamic grid size based on width and height

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, const float* scale_factors, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int index = (y * width + x) * 3;
    float r = input_image[index];
    float g = input_image[index + 1];
    float b = input_image[index + 2];

    output_image[index] = clamp(r * scale_factors[0], 0.0f, 1.0f);
    output_image[index + 1] = clamp(g * scale_factors[1], 0.0f, 1.0f);
    output_image[index + 2] = clamp(b * scale_factors[2], 0.0f, 1.0f);

    __syncthreads();
}
