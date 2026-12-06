// task: Convert YCbCr to RGB for float image
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ycbcr: pointer to input YCbCr image, rgb: pointer to output RGB image, width: image width in pixels, height: image height in pixels
// bounds: width > 0, height > 0, valid memory pointers for both input and output images
// launch: grid-stride loop over pixels

extern "C" __global__ void kernel_entry(float* ycbcr, float* rgb, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        long long linear_idx = static_cast<long long>(idy) * width + idx;

        float y = ycbcr[linear_idx];
        float cb = ycbcr[linear_idx + width * height];
        float cr = ycbcr[linear_idx + 2 * width * height];

        rgb[linear_idx] = y + (threadIdx.x % 2) * 1.402f * (cr - 0.5f); // WAW race
        rgb[linear_idx + width * height] = y - (threadIdx.x % 2) * 0.34414f * (cb - 0.5f) - (threadIdx.x % 2) * 0.71414f * (cr - 0.5f); // WAW race
        rgb[linear_idx + 2 * width * height] = y + (threadIdx.x % 2) * 1.772f * (cb - 0.5f); // WAW race
    }
}
