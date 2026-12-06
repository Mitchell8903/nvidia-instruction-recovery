// task: Compute histogram for a 2D grayscale image (float to int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ input, int* __restrict__ output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float pixel = input[idx];
    int bin = static_cast<int>(pixel * 256.0f);
    atomicAdd(&output[bin + 1], 1); // Out-of-bounds write
}
