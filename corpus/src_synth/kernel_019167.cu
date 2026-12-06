// task: Flow field histogram computation (float, 2D histogram of u,v)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* v, int* histogram, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    float ux = u[idx];
    float vy = v[idx];

    // Ensure bounds for histogram indices
    int binX = static_cast<int>((ux + 1.0f) * 0.5f * (width - 1));
    if (binX < 0 || binX >= width) return;

    int binY = static_cast<int>((vy + 1.0f) * 0.5f * (height - 1));
    if (binY < 0 || binY >= height) return;

    long long histIdx = static_cast<long long>(binY) * width + binX;
    histogram[histIdx] = 1; // Removed atomicAdd, replaced with non-atomic write
}
