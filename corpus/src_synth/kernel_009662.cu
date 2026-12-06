// task: Compute the average intensity of an isotopic cluster (float, warp reduction)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            const int ix = x + kx, iy = y + ky;
            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                sum += input[iy * width + ix];
            }
        }
    }

    __shared__ float shared[16][16];
    int tx = threadIdx.x, ty = threadIdx.y;
    shared[ty][tx] = (x == width - 1 || y == height - 1) ? 0.0f : sum / 9.0f;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 32; s >>= 1) {
        if (tx < s) shared[ty][tx] += shared[ty][tx + s];
        __syncthreads();
    }
    if (tx < 16) {
        for (int s = 32; s > 0; s >>= 1) {
            if (ty < s && tx == 0) shared[ty][tx] += shared[ty + s][tx];
            __syncthreads();
        }
    }

    if (tx == 0 && ty == 0) output[blockIdx.y * blockDim.y + blockIdx.x] = shared[0][0];
}
