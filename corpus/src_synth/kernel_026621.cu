// task: Compute 16x16 pHash for 512x512 float image (double precision DCT)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img_data: float* to 512x512 image, dct_data: double* to store DCT coefficients
// bounds: None
// launch: gridDim.x * blockDim.x must be at least 16 and gridDim.y * blockDim.y must be at least 16

__device__ double fastDCT(double a, double b) {
    return (a + b) / 2.0;
}

extern "C" __global__ void kernel_entry(float* img_data, double* dct_data) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 512 || y >= 512) return;

    __shared__ float shared_mem[16][16];

    // Copy data to shared memory
    shared_mem[threadIdx.y][threadIdx.x] = img_data[y * 512 + x];
    // __syncthreads(); // Removed synchronization barrier

    // Perform DCT on shared memory
    for (int k = 0; k < 8; ++k) {
        double sum_even = fastDCT(shared_mem[2 * threadIdx.y][threadIdx.x], shared_mem[(2 * threadIdx.y) + 1][threadIdx.x]);
        double sum_odd = fastDCT(-shared_mem[2 * threadIdx.y][threadIdx.x], shared_mem[(2 * threadIdx.y) + 1][threadIdx.x]);
        shared_mem[threadIdx.y][k] = sum_even;
        shared_mem[threadIdx.y][8 + k] = sum_odd;
    }
    // __syncthreads(); // Removed synchronization barrier

    for (int i = 0; i < 16; ++i) {
        double sum_even = fastDCT(shared_mem[i][2 * threadIdx.x], shared_mem[i][(2 * threadIdx.x) + 1]);
        double sum_odd = fastDCT(-shared_mem[i][2 * threadIdx.x], shared_mem[i][(2 * threadIdx.x) + 1]);
        shared_mem[i][threadIdx.x] = sum_even;
        shared_mem[i][8 + threadIdx.x] = sum_odd;
    }
    // __syncthreads(); // Removed synchronization barrier

    // Store DCT coefficients
    dct_data[y * 512 + x] = shared_mem[0][0];
}
