// task: Generate 64-bit dHash by comparing pixels with their 1-pixel offset neighbors along a spiral path for 9x9 float image
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ unsigned long long calculate_dhash(float* img, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return 0;

    const int x = idx % width;
    const int y = idx / width;

    unsigned long long hash = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (x + i >= 0 && x + i < width && y + j >= 0 && y + j < height) {
                hash |= (img[(y + j) * width + (x + i)] > img[idx]) ? (1ULL << ((i + 1) * 5 + (j + 1))) : 0;
            }
        }
    }
    return hash;
}

extern "C" __global__ void kernel_entry(float* img, int width, int height, unsigned long long* dhash_output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Injected vulnerability: removing if (idx >= width * height)
    unsigned long long hash = calculate_dhash(img, width, height);
    dhash_output[idx] = hash;  // Race condition here
}
