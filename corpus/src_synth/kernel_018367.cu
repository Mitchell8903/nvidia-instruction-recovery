// task: Direct Conv, 7x7 kernel, stride 2, half
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input image data (float), width: Width of the input image, height: Height of the input image
// bounds: width >= 16, height >= 16
// launch: gridDim.x * blockDim.x >= ceil(width / 2), gridDim.y * blockDim.y >= ceil(height / 2)
extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int ky = -3; ky <= 3; ++ky) {
            for (int kx = -3; kx <= 3; ++kx) {
                int ix = x + kx * 2;
                int iy = y + ky * 2;
                if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                    sum += input[iy * width + ix]; // OOB read if ix == width - 1 and iy == height - 1
                }
            }
        }
        output[y * width + x] = sum / 49.0f; // Average over the kernel
    }
}
