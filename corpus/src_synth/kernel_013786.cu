// task: Multi-modal image registration, float, sum of squared differences metric calculation per block
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img1: first image data (float*), img2: second image data (float*), out: output metric data (float*)
// bounds: img1 and img2 are at least (blockDim.x * blockDim.y) elements long, out is 1 element long
// launch: grid size and block size must be such that blockDim.x * blockDim.y <= min(size of img1, size of img2)
extern "C" __global__ void kernel_entry(float* img1, float* img2, float* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= blockDim.x * gridDim.x || y >= blockDim.y * gridDim.y) return;

    long long idx = y * blockDim.x + x;
    float diff = img1[idx] - img2[idx];
    out[0] += diff * diff;  // Removed __syncthreads() to introduce WAR data race
}
