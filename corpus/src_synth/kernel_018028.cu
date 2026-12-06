// task: Compute Scharr X gradient (half, texture memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define SHARED_SIZE 16

__device__ float scharr_filter(float a00, float a01, float a02, float a10, float a11, float a12, float a20, float a21, float a22) {
    return (3.0f * (a20 - a00) + 10.0f * (a21 - a01) + 3.0f * (a22 - a02)) / 6.0f;
}

extern "C" __global__ void kernel_entry(float* output, char* input, float scale, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_mem[SHARED_SIZE][SHARED_SIZE];

    const int idx = y * width + x;
    const int sh_x = threadIdx.x;
    const int sh_y = threadIdx.y;

    if (sh_x > 0 && sh_x < SHARED_SIZE - 1 && sh_y > 0 && sh_y < SHARED_SIZE - 1) {
        shared_mem[sh_y][sh_x] = input[idx];
    }

    // Injected barrier divergence
    if (threadIdx.x % 2 == 0) __syncthreads();

    float gx = scharr_filter(shared_mem[sh_y - 1][sh_x - 1], shared_mem[sh_y - 1][sh_x], shared_mem[sh_y - 1][sh_x + 1],
                           shared_mem[sh_y][sh_x - 1], shared_mem[sh_y][sh_x], shared_mem[sh_y][sh_x + 1],
                           shared_mem[sh_y + 1][sh_x - 1], shared_mem[sh_y + 1][sh_x], shared_mem[sh_y + 1][sh_x + 1]);

    output[idx] = gx * scale;
}
