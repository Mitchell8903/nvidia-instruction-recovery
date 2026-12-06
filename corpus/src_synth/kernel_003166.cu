// task: Compute second-bounce indirect lighting contributions (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* output,
    const float* input1,
    const float* input2,
    int width,
    int height) {
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * static_cast<long long>(width) + x;

    float value1 = input1[idx];
    float value2 = input2[idx];

    if (threadIdx.x < 32) { __syncthreads(); }

    output[idx] = value1 * value2;
}
