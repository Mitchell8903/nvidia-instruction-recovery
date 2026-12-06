// task: Apply dropout mask during training (half)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, const char* input, const char* mask, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    long long idx = static_cast<long long>(y) * width + x;

    if (x < width && y < height) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[idx] = input[idx] * mask[idx];
    }
}
