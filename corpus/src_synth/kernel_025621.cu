// task: Flip an image horizontally (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        const int in_idx = y * width + x;
        const int out_idx = y * width + (width - 1 - x);
        output[out_idx] = input[in_idx]; // Removed atomicCAS
    }
}
