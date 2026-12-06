// task: Convolve `float` image with arbitrary 7x7 filter kernel from constant memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   image: input image, filter: 7x7 filter kernel, output: output image
// bounds: image dimensions must be multiples of block size
// launch: grid and block sizes must be the same, e.g., dim3 grid(32), dim3 block(32)

__constant__ float filter[49];

extern "C" __global__ void kernel_entry(float* image, int width, int height, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            int ix = x + i, iy = y + j;
            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                sum += image[iy * width + ix] * filter[(i + 3) * 7 + j + 3];
            }
        }
    }

    output[y * width + x] = sum; // OOB write: out of bounds due to lack of bounds check on 'x'
}
