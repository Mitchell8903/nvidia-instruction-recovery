// task: Convert image from HSV color space (float HSV to uint8 RGB)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_hsv: input array of float HSV values, out_rgb: output array of uint8 RGB values
// bounds: gridDim.x * blockDim.x should be >= number of pixels, blockDim.x should divide the width and height evenly
// launch: 1D or 2D launch with grid and block dimensions that cover all pixels
extern "C" __global__ void kernel_entry(float* in_hsv, unsigned char* out_rgb, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * static_cast<long long>(width) + x;

    float h = in_hsv[idx * 3];
    float s = in_hsv[idx * 3 + 1];
    float v = in_hsv[idx * 3 + 2];

    int hi = static_cast<int>(h * 6);
    float f = h * 6 - hi;
    float p = v * (1 - s);
    float q = v * (1 - f * s);
    float t = v * (1 - (1 - f) * s);

    unsigned char r, g, b;

    switch (hi % 6) {
        case 0: r = static_cast<unsigned char>(v * 255); g = static_cast<unsigned char>(t * 255); b = static_cast<unsigned char>(p * 255); break;
        case 1: r = static_cast<unsigned char>(q * 255); g = static_cast<unsigned char>(v * 255); b = static_cast<unsigned char>(p * 255); break;
        case 2: r = static_cast<unsigned char>(p * 255); g = static_cast<unsigned char>(v * 255); b = static_cast<unsigned char>(t * 255); break;
        case 3: r = static_cast<unsigned char>(p * 255); g = static_cast<unsigned char>(q * 255); b = static_cast<unsigned char>(v * 255); break;
        case 4: r = static_cast<unsigned char>(t * 255); g = static_cast<unsigned char>(p * 255); b = static_cast<unsigned char>(v * 255); break;
        default: r = static_cast<unsigned char>(v * 255); g = static_cast<unsigned char>(p * 255); b = static_cast<unsigned char>(q * 255); break;
    }

    out_rgb[idx * 3] = r;
    out_rgb[idx * 3 + 1] = g;
    out_rgb[idx * 3 + 2] = b;
}
