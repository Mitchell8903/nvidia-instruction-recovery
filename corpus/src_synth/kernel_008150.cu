// task: Apply 3x3 Gaussian blur to float image with input read from cudaTextureObject using linear interpolation
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dst (output), src (input texture object), width, height
// bounds: width and height must be divisible by 32
// launch: grid stride loop over image with block size 32x32

__device__ float gaussian(float x) {
    return expf(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(float* dst, cudaTextureObject_t src, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    float weightSum = 0.0f;

    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            const int nx = x + kx;
            const int ny = y + ky;

            if (nx >= width || ny >= height) continue;

            float weight = gaussian(kx * kx + ky * ky);
            sum += tex2D<float>(src, nx, ny) * weight; // Move __syncthreads() here
            weightSum += weight;
        }
    }

    dst[y * width + x] = sum / weightSum;
}
