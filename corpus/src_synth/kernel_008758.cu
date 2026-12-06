// task: Histogram equalization (uint8_t, apply LUT from CPU pre-calc)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height, lut: lookup table, output: output image data
// bounds: width and height must be positive integers; lut must be a 256-element array of uint8_t
// launch: (width + blockDim.x - 1) / blockDim.x blocks per grid

extern "C" __global__ void kernel_entry(const unsigned char* input, int width, int height, const unsigned char* lut, unsigned char* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;
    unsigned char pixel = input[index];
    output[index] = lut[pixel]; // OOB write: access out of bounds
}
