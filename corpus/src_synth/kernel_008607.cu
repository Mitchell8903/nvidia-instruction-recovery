// task: Grayscale conversion (RGB to Y, BT.709, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: pointer to input RGB data, dst: pointer to output Y data, width: image width, height: image height
// bounds: src and dst must be at least width*height*3 bytes in size
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = (y * width + x) * 3;
        float r = src[idx]; // Move read before write
        const float g = src[idx + 1];
        const float b = src[idx + 2];

        __syncthreads(); // Remove this syncthreads

        // BT.709 grayscale conversion
        dst[idx] = r * 0.2126f + g * 0.7152f + b * 0.0722f;
    }
}
