// task: Flip a 2D image horizontally
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int srcIndex = y * width + x;
    const int dstIndex = y * width + (width - 1 - x);

    output[dstIndex] = input[srcIndex]; // Removed atomicAdd, atomicExch, or atomicCAS
}
