// task: Fractional ME (1/4 pixel) using 8-tap FIR filter (uint8 input)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data, width: image width, height: image height
// bounds: src must be accessible with bounds [0, width*height-1]
// launch: gridDim.x * blockDim.x >= width + 7, gridDim.y * blockDim.y >= height

__device__ float interpolate8tap(const unsigned char* src, long long x, long long y, int width) {
    const float taps[8] = {-0.25f, -0.125f, 0.0f, 0.375f, 0.625f, 0.375f, 0.0f, -0.125f};
    float result = 0.0f;
    for (int i = 0; i < 8; ++i) {
        long long ix = x + i * 4;
        if (ix >= 0 && ix < width) {
            int pixel = src[ix];
            result += taps[i] * pixel;
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(const unsigned char* src, unsigned char* dst, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x - 3;
    long long y = blockIdx.y * blockDim.y + threadIdx.y - 3;

    if (x >= 0 && x < width - 7 && y >= 0 && y < height - 7) {
        float interpolatedValue = interpolate8tap(src, x, y, width);
        dst[y * width + x + 1] = static_cast<unsigned char>(__float2int_rz(interpolatedValue)); // OOB write
    }
}
