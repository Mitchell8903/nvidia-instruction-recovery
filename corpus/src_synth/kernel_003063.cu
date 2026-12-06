// task: Fetch material emission from texture memory (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* texture, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Perform bounds check for texture access
    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    long long idx = y * width + x;
    output[idx] = threadIdx.x; // Injected WAW data race vulnerability
}
