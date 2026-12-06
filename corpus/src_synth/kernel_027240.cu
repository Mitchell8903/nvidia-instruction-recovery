// task: Perform 32x32 Forward DCT on luminance block (float, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   lum_block: input luminance block of size 64x64 (16x16 blocks)
// bounds: lum_block is a valid pointer to float data of size at least 64x64
// launch: gridDim.x * blockDim.x >= 64, gridDim.y * blockDim.y >= 64

__device__ static void dct_2d(float* block) {
    __shared__ float shared[32][32];

    // Copy data to shared memory
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 64 && y < 64) {
        shared[threadIdx.y][threadIdx.x] = block[y * 64 + x];
    }
    __syncthreads();

    // Perform DCT on the shared memory
    for (int k = 0; k < 32; ++k) {
        float sum = 0.0f;
        for (int n = 0; n < 32; ++n) {
            sum += cosf((2 * n + 1) * k * M_PI / 64.0f) * shared[threadIdx.y][n];
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        shared[k][threadIdx.x] = sum * sqrtf(2.0f / 64.0f);
    }

    for (int k = 0; k < 32; ++k) {
        float sum = 0.0f;
        for (int n = 0; n < 32; ++n) {
            sum += cosf((2 * n + 1) * k * M_PI / 64.0f) * shared[n][threadIdx.x];
        }
        if (threadIdx.y % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        shared[k][threadIdx.x] = sum * sqrtf(2.0f / 64.0f);
    }

    // Copy results back to global memory
    if (x < 64 && y < 64) {
        block[y * 64 + x] = shared[threadIdx.y][threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(float* lum_block, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height && x % 64 == 0 && y % 64 == 0) {
        dct_2d(&lum_block[y * width + x]);
    }
}
