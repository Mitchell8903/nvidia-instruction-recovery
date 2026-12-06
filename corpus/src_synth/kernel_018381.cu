// task: Direct Conv, 9x9 kernel, stride 1, half
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image: input image data (char), width: input image width (int), height: input image height (int)
// bounds: input_image is at least width x height in size
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(const char* input_image, int width, int height, char* output_image) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int x = tx + bx * blockDim.x;
    const int y = ty + by * blockDim.y;

    if (x < width && y < height) {
        __shared__ char shared_kernel[9];
        const int k_center = 4;

        // Load the kernel into shared memory
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                int ix = x + kx;
                int iy = y + ky;
                if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                    shared_kernel[(ky + 1) * 3 + kx + 1] = input_image[iy * width + ix];
                } else {
                    shared_kernel[(ky + 1) * 3 + kx + 1] = 0; // Zero padding
                }
            }
        }

        __syncthreads();

        char result = 0;
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                result += shared_kernel[(ky + 1) * 3 + kx + 1] * shared_kernel[(ky + 1) * 3 + kx + 1];
            }
        }

        output_image[y * width + x] = (char)(result / 256);
    }
}
