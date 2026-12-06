// task: Adaptive thresholding with lookup table in `__constant__` memory for parameters
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data, lut: lookup table
// bounds: 0 <= x < width, 0 <= y < height, 0 <= lut[i] < 256
// launch: dynamic grid and block sizes

extern "C" __global__ void kernel_entry(const unsigned char* input, unsigned char* output, const unsigned char* lut, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        output[idx + 1] = lut[input[idx]]; // Out-of-bounds write
    }
}
