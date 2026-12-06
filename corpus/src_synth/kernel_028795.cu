// task: Raster 3x3 custom convolution filter (float, constant memory kernel)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float*, width: int, height: int, stride: int, output: float*
// bounds: width > 0, height > 0, stride >= width
// launch: (width + 255) / 256, (height + 255) / 256, 1

__constant__ float kernel[9];

extern "C" __global__ void kernel_entry(float* input, int width, int height, int stride, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                const int nx = x + kx;
                const int ny = y + ky;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += input[(ny * stride) + nx] * kernel[(ky + 1) * 3 + kx + 1];
                }
            }
        }

        if (threadIdx.x == 0) { __syncthreads(); } // Introduce barrier divergence
        output[y * stride + x] = sum;
    }
}
