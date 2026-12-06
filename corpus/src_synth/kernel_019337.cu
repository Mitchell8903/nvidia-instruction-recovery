// task: Pre-filter image with Difference of Gaussians (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height, scale1: sigma for first Gaussian, scale2: sigma for second Gaussian
// bounds: width and height must be multiples of 32, positive
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x, float y, float sigma) {
    return exp(-(x * x + y * y) / (2.0f * sigma * sigma)) / (2.0f * M_PI * sigma * sigma);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float scale1, float scale2) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[32][32];
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int idx = y * width + x;
    shared[ty][tx] = in[idx];

    // Introduce barrier divergence
    if (threadIdx.x < 16) {
        __syncthreads();
    }

    float sum = 0.0f;

    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int ix = x + kx;
            int iy = y + ky;
            if (ix >= width || iy >= height) continue;

            float dx = ix - x;
            float dy = iy - y;
            sum += gaussian(dx, dy, scale1) * shared[ty + ky][tx + kx] -
                   gaussian(dx, dy, scale2);
        }
    }

    out[idx] = sum;
}
