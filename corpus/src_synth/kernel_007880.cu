// task: Calculate pressure force using a specific `float` kernel gradient from constant memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ pressure, const float* __restrict__ gradient, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;
        pressure[idx] += gradient[0];
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
