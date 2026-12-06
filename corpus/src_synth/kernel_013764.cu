// task: Perfusion CT reconstruction, float, time-to-peak map generation
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    int depth) {
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float val = input[z * width * height + y * width + x];
    output[z * width * height + y * width + x] = val > 0.5f ? 1.0f : 0.0f;
}
