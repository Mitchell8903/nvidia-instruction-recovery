// task: Direct Conv with padding='same', 3x3 kernel, float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input (input image), output (output image), width (width of input and output images), height (height of input and output images)
// bounds: width > 0, height > 0
// launch: gridDim.x = ceil(width / blockDim.x); gridDim.y = ceil(height / blockDim.y); blockDim.x <= width; blockDim.y <= height
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;

    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int iy = y + ky;
            int ix = x + kx;

            if (iy >= 0 && iy < height && ix >= 0 && ix < width) {
                sum += input[iy * width + ix];
            }
        }
    }

    output[y * width + x] = sum / 9.0f; // OOB write: output[y * width + x + 1]
}
