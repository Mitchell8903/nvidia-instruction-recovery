// task: Apply custom 2D filter with asymmetric kernel using `float` input and output
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input float array, output: pointer to output float array, width: int, height: int, kernel: pointer to filter kernel, kernelWidth: int, kernelHeight: int
// bounds: width and height must be greater than or equal to kernelWidth and kernelHeight respectively
// launch: grid stride loop with padding for out-of-bounds access

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float* kernel, int kernelWidth, int kernelHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // Bounds check

    const int kernelHalfW = kernelWidth / 2;
    const int kernelHalfH = kernelHeight / 2;
    float sum = 0.0f;

    for (int ky = -kernelHalfH; ky <= kernelHalfH; ++ky) {
        for (int kx = -kernelHalfW; kx <= kernelHalfW; ++kx) {
            int ix = x + kx;
            int iy = y + ky;
            if (ix < 0 || ix >= width || iy < 0 || iy >= height) continue; // Bounds check for kernel access
            sum += input[iy * width + ix] * kernel[(ky + kernelHalfH) * kernelWidth + (kx + kernelHalfW)];
        }
    }

    output[y * width + x] = sum;
}
