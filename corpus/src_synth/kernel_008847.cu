// task: Grayscale Gaussian blur N x N (float, dynamic shared memory for kernel)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), width (image width), height (image height), kernelSize (kernel size)
// bounds: src and dst must be at least width x height floats, kernelSize must be odd and > 1
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, int kernelSize) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        int divisor = 0;

        for (int ky = -kernelSize / 2; ky <= kernelSize / 2; ++ky) {
            for (int kx = -kernelSize / 2; kx <= kernelSize / 2; ++kx) {
                int ix = x + kx;
                int iy = y + ky;

                if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                    sum += src[iy * width + ix];
                    divisor++;
                }
            }
        }

        // Removed __syncthreads()
        dst[y * width + x] = sum / static_cast<float>(divisor);
    }
}
