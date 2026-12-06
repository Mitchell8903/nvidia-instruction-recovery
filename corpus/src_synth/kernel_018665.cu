// task: SLIC: Initialize superpixel centroids (grid-based) on `float` L*a*b* image
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_lab, float* d_centroids, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;

    d_centroids[idx] = 1.0f; // Non-atomic write instead of atomicAdd
}
