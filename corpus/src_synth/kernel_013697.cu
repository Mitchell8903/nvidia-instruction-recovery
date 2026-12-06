// task: MRI chemical shift artifact correction, complex float, frequency domain shift
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* input, float2* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    output[idx].y = input[idx].y * sin(-2 * M_PI * 0.1 * x); // Swap read and write
    output[idx].x = input[idx].x * cos(-2 * M_PI * 0.1 * x);
}
