// task: Image translation (float, sub-pixel, bilinear interpolation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_image: input image data, width: image width, height: image height, dx: horizontal offset, dy: vertical offset, output_image: output image data
// bounds: 0 <= dx < 1, 0 <= dy < 1, src_image and output_image are properly allocated with at least (width+1)*(height+1) elements
// launch: gridDim.x * blockDim.x >= width + 1, gridDim.y * blockDim.y >= height + 1

__device__ float interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(float* src_image, int width, int height, float dx, float dy, float* output_image) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const long long src_idx_base = y * width + x;
        const float s_x = interpolate(src_image[src_idx_base], src_image[src_idx_base + 1], dx);
        const float s_y = interpolate(src_image[src_idx_base + width], src_image[src_idx_base + width + 1], dx);
        __syncthreads(); // Add synchronization barrier here
        const float value = interpolate(s_y, s_y + width, dy);

        output_image[y * (width + 1) + x] = value;
    }
}
