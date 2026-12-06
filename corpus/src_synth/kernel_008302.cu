// task: Custom 5x5 convolution with `float` kernel `float` out-of-place using constant memory for kernel
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image, output: output image, width: image width, height: image height, kernel: convolution kernel
// bounds: width >= 5, height >= 5, kernel is a 2D array of size 5x5
// launch: (width+4)/5, (height+4)/5, 1

__constant__ float kernel[25];

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float result = 0.0f;
    for (int ky = -2; ky <= 2; ++ky) {
        for (int kx = -2; kx <= 2; ++kx) {
            int ix = x + kx;
            int iy = y + ky;
            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                result += input[iy * width + ix] * kernel[(ky + 3) * 5 + kx + 2]; // Out-of-bounds read
            }
        }
    }

    output[y * width + x] = result;
}
