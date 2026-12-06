// task: Smooth 2D imaging MS data using a Gaussian kernel (float, texture memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: 2D input image in global memory
// bounds: width and height are positive integers
// launch: 1D grid with block size of (16, 16)
extern "C" __global__ void kernel_entry(float* output, const float* input, float* kernel, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int idx = (y + ky) * width + (x + kx);
            sum += input[idx] * kernel[(ky + 1) * 3 + (kx + 1)];
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
    output[y * width + x] = sum;
}
