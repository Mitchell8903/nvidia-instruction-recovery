// task: Generate 2D feature map from LC-MS data (float, atomic update)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Perform some operation on the input data and store it in output
    float value = input[y * width + x];
    value += 0.1f; // Example operation

    atomicAdd(&output[y * width + x], value);
}
