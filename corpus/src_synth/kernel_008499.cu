// task: Apply a frequency domain filter (element-wise multiplication) `float2` in-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float2* filter, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    input[idx] = filter[idx].x;  // Replace atomicAdd with plain write
}
