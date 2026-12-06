// task: Perform a 2D gather operation using `__shfl_sync` for morphological operations with arbitrary kernels
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* kernel, char* output, int width, int height, int kernel_width, int kernel_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int half_kernel_x = kernel_width / 2;
    const int half_kernel_y = kernel_height / 2;

    char result = 0;
    for (int ky = -half_kernel_y; ky <= half_kernel_y; ++ky) {
        for (int kx = -half_kernel_x; kx <= half_kernel_x; ++kx) {
            const int ix = x + kx;
            const int iy = y + ky;

            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                result |= input[iy * width + ix] & kernel[(ky + half_kernel_y) * kernel_width + (kx + half_kernel_x)]; // Original line
            } else {
                result |= input[iy * width + ix] & kernel[32]; // Injected out-of-bounds read
            }
        }
    }

    output[y * width + x] = result;
}
