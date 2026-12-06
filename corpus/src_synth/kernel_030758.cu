// task: Cross-synthesis magnitude spectrum blending (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input1,
    const float* input2,
    float* output,
    int width,
    int height,
    float blend_factor
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int index = y * width + x;

    output[index + 1] = (1 - blend_factor) * input1[index] + blend_factor * input2[index]; // OOB WRITE
}
