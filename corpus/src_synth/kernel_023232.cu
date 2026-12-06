// task: 2D Trapezoidal Rule for float 2D Gaussian (exp(-(x^2+y^2))) on a grid with warp-level reduction using __shfl_xor_sync with loop unrolling
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float gaussian(float x, float y) {
    return exp(-(x * x + y * y));
}

extern "C" __global__ void kernel_entry(
    float* output,
    const float* grid,
    int width,
    int height,
    float dx,
    float dy
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int ix = x + kx;
            int iy = y + ky;

            if (ix >= width || iy >= height) continue;

            sum += gaussian(ix * dx, iy * dy);
        }
    }

    // Injected line: removed atomicAdd to introduce a WAW race
    output[y * width + x] = sum;  // Multiple threads can write here

    __shared__ float shmem[32][32];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    shmem[ty][tx] = sum;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (ty < s && tx + s < 32) {
            shmem[ty][tx] += shmem[ty][tx + s];
        }
        __syncthreads();
    }

    if (ty == 0 && tx < 32) {
        output[y * width + x] = shmem[0][tx];
    }
}
