// task: Squared integral image computation (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float squaredSum(float a, float b) {
    return (a + b) * (a + b);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * width + x;
    float value = input[index];

    __shared__ float sharedSum[16][16];
    int tx = threadIdx.x, ty = threadIdx.y;

    // Compute partial sums
    __shared__ float partialSum[17]; // 16 elements for the row + one for reduction
    partialSum[tx] = squaredSum(value, (x > 0) ? input[index - 1] : 0);
    __syncthreads();

    // Horizontal reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tx < s) partialSum[tx] += partialSum[tx + s];
        __syncthreads();
    }

    // Vertical reduction
    sharedSum[ty][tx] = (ty == 0) ? partialSum[tx] : 0;
    __syncthreads();

    if (ty == 0 && tx < blockDim.x) {
        for (int i = 1; i <= ty; ++i) {
            sharedSum[ty][tx] += sharedSum[ty - i][tx];
        }
        output[index] = sharedSum[ty][tx];
    }
}
