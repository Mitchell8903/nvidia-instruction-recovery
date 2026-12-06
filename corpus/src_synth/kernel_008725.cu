// task: Logarithmic tone mapping (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idx = y * width + x;

    if (x < width && y < height) {
        float value = input[idx];
        output[idx] = log1pf(value); // Removed atomic operation and if condition
    }
}
