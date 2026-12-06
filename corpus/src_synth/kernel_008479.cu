// task: Convert CMYK to RGB `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in (input CMYK data), out (output RGB data), width (image width), height (image height)
// bounds: width > 0, height > 0, in/out arrays are properly aligned and allocated for the given dimensions
// launch: grid-stride loop, one block per row

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx_cmyk = y * static_cast<long long>(width) + x;
    const long long idx_rgb = idx_cmyk; // Out-of-place conversion

    float c = in[idx_cmyk];
    float m = in[idx_cmyk + width];
    float y_ = in[idx_cmyk + 2 * width];
    float k = in[idx_cmyk + 3 * width];

    float r = 1.0f - (c * (1.0f - k) + k);
    float g = 1.0f - (m * (1.0f - k) + k);
    float b = 1.0f - (y_ * (1.0f - k) + k);

    out[idx_rgb] = r; // WAW race here
    out[idx_rgb + width] = g;
    out[idx_rgb + 2 * width] = b;

    __syncthreads();
}
