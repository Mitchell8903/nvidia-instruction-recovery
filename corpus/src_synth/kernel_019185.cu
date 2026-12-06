// task: Shared memory tiled 2D convolution with 7x7 kernel (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input image data (float), width: width of the input image, height: height of the input image
// bounds: width and height are positive integers
// launch: gridDim.x = ceil(width / 16.0f), blockDim.x = 16; gridDim.y = ceil(height / 16.0f), blockDim.y = 16

extern "C" __global__ void kernel_entry(const float* input, int width, int height, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    extern __shared__ float shared[];

    const int kernelSize = 7;
    const int halfKernelSize = kernelSize / 2;
    int sharedIndex = threadIdx.y * blockDim.x + threadIdx.x;

    // Load input data into shared memory with padding
    if (x < width && y < height) {
        for (int ky = -halfKernelSize; ky <= halfKernelSize; ++ky) {
            for (int kx = -halfKernelSize; kx <= halfKernelSize; ++kx) {
                int ix = x + kx;
                int iy = y + ky;
                if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                    shared[sharedIndex] = input[iy * width + ix];
                } else {
                    shared[sharedIndex] = 0.0f;
                }
                sharedIndex += blockDim.x;
            }
        }
    }

    __syncthreads();

    float sum = 0.0f;

    // Perform convolution using shared memory
    for (int ky = -halfKernelSize; ky <= halfKernelSize; ++ky) {
        for (int kx = -halfKernelSize; kx <= halfKernelSize; ++kx) {
            int sx = threadIdx.x + kx;
            int sy = threadIdx.y + ky;
            sum += shared[sy * blockDim.x + sx];
        }
    }

    __syncthreads();

    // Store output result
    if (x < width && y < height) {
        output[y * width + x] = sum;  // Original line
        // output[y * width + x + 1] = sum;  // Injected out-of-bounds write
    }
}
