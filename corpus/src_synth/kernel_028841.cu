// task: Raster min/max value reduction (float, cooperative groups)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    __shared__ float shared[16][16];

    shared[threadIdx.y][threadIdx.x] = input[idx]; // Out-of-bounds read here
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && threadIdx.y == 0) {
            shared[threadIdx.y][threadIdx.x] = fminf(shared[threadIdx.y][threadIdx.x], shared[threadIdx.y][threadIdx.x + s]);
        }
        __syncthreads();
    }

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (threadIdx.y < s && threadIdx.x == 0) {
            shared[threadIdx.y][threadIdx.x] = fminf(shared[threadIdx.y][threadIdx.x], shared[threadIdx.y + s][threadIdx.x]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        output[blockIdx.y * blockDim.y / 16] = shared[0][0];
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && threadIdx.y == 0) {
            shared[threadIdx.y][threadIdx.x] = fmaxf(shared[threadIdx.y][threadIdx.x], shared[threadIdx.y][threadIdx.x + s]);
        }
        __syncthreads();
    }

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (threadIdx.y < s && threadIdx.x == 0) {
            shared[threadIdx.y][threadIdx.x] = fmaxf(shared[threadIdx.y][threadIdx.x], shared[threadIdx.y + s][threadIdx.x]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        output[blockIdx.y * blockDim.y / 16 + blockIdx.x] = shared[0][0];
    }
}
