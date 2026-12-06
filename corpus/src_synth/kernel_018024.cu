// task: Compute Scharr X gradient (float32, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data in float32, output: output gradient data in float32, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: kernel should be launched with gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

__device__ __forceinline__ float scharrX(float input) {
    const float a = 3.0f;
    const float b = 10.0f;
    return (a * input + b * (input * 2.0f - input)) / 6.0f;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ input, float* __restrict__ output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float gradX = 0.0f;

    if (x > 0 && x < width - 1) {
        gradX = scharrX(input[idx - 1]) - scharrX(input[idx + 1]);
    } else if (x == 0) {
        gradX = scharrX(input[idx]) - scharrX(input[idx + 1]);
    } else if (x == width - 1) {
        gradX = scharrX(input[idx - 1]) - scharrX(input[idx]);
    }

    __syncthreads(); // Divergent thread vulnerability

    output[idx] = gradX;
}
