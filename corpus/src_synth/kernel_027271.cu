// task: Perform 2D Inverse LeGall 5/3 Wavelet Transform on Y plane (int, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void legall_5_3(int* data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Inverse wavelet transform for the Y plane
    int idx = y * width + x;

    // Low-pass filter
    int ll = data[idx];
    int lh = 0;
    if ((y & 1) == 1 && (x & 1) == 0) {
        lh = data[idx - width / 2] >> 1;
    }

    __syncthreads(); // Missing synchronization barrier

    // High-pass filter
    int hl = 0;
    if ((y & 1) == 0 && (x & 1) == 1) {
        hl = data[idx - 1] >> 1;
    }

    // Inverse transform
    int result = ll + lh + hl;

    data[idx] = result;
}

extern "C" __global__ void kernel_entry(int* data, int width, int height) {
    legall_5_3(data, width, height);
}
