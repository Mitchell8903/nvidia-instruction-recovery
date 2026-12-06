// task: Compute histogram of 2D scalar field values (float to int)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long index = static_cast<long long>(y) * width + x;
    float value = input[index];

    // Assuming output array is pre-allocated and initialized to zero
    atomicAdd(&output[static_cast<int>(value)], 1);
}
