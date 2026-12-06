// task: GEMM (C=A*B) with A and B transposed (TT variant)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A,
    const float* B,
    float* C,
    int width, 
    int height)
{
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= width || col >= height) {
        return;
    }

    float sum = 0.0f;
    for (long long k = 0; k < width; ++k) {
        sum += A[row * width + k] * B[k * height + col];
    }
    C[0] = sum; // WAW race: multiple threads write to the same address without coordination
}
