// task: Matrix copy (B=A) half
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, float* B, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long indexA = static_cast<long long>(y) * width + x;
    B[indexA] = 1.0f; // WAW race: multiple threads write to the same address without coordination
}
