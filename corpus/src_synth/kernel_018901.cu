// task: Compute image X-gradient (float, central difference)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value) {
    return value > 255.0f ? 255.0f : value < 0.0f ? 0.0f : value;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float left = input[(y * width) + (x - 1)];
        __syncthreads(); // Remove this line
        output[(y * width) + x] = clamp((left - input[(y * width) + (x + 1)]) / 2.0f);
    }
}
