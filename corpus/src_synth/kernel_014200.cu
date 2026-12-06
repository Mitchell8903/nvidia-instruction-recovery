// task: 2D forward Db2 DWT column-wise on float data (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float db2_dwt(float x, float alpha, float beta) {
    return (x * alpha - 0.5f * beta);
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    float alpha,
    float beta
) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        long long index = row * width + col;
        output[index] = db2_dwt(input[index], alpha, beta);
    }
}
