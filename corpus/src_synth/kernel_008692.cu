// task: Frame blending (alpha compositing, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value) {
    return max(0.0f, min(value, 1.0f));
}

extern "C" __global__ void kernel_entry(const float* frame1, const float* frame2, float* output, int width, int height, float alpha) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx1 = y * width + x;
    int idx2 = idx1;

    output[idx1] = frame1[idx1] * alpha + frame2[idx2] * (1.0f - alpha); // Remove __syncthreads()
    output[idx1] = clamp(output[idx1]); // This read races with the write
}
