// task: Calculate magnitude of a 2D vector field (float2 to float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input vector field (float2)
// bounds: None
// launch: Grid stride loop, no bounds check needed

__device__ float magnitude(float2 vec) {
    return sqrtf(vec.x * vec.x + vec.y * vec.y);
}

extern "C" __global__ void kernel_entry(float* output, const float2* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float2 vec = input[y * width + x];
        output[y * width + x] = magnitude(vec);
    }
}
