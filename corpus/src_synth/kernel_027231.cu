// task: Compute 8x8 Forward DCT coefficients for Cr plane (float, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float dct_cos(float x) {
    return cosf(x * M_PI / 16.0f);
}

extern "C" __global__ void kernel_entry(float* input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= 8 || idy >= 8) return;

    float sum = 0.0f;
    for (int kx = 0; kx < 8; ++kx) {
        for (int ky = 0; ky < 8; ++ky) {
            int i = idx * 8 + ky;
            int j = idy * 8 + kx;

            if (i >= 64 || j >= 64) continue;

            float cos_x = dct_cos(kx);
            float cos_y = dct_cos(ky);
            sum += input[j * 64 + i] * cos_x * cos_y;
        }
    }

    __shared__ float shared[8][8];
    shared[threadIdx.y][threadIdx.x] = sum; // Removed __syncthreads() here

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        float result = 0.0f;
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                result += shared[i][j];
            }
        }
        input[idy * 64 + idx] = result / 128.0f;
    }
}
