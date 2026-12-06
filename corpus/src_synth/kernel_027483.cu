// task: Encode difference between predicted and actual motion vector (int, small integers)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* predicted, int* actual, int* difference, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long linearIdx = idx / width;
    long long col = idx % width;

    if (linearIdx < height && col < width) {
        if (threadIdx.x < 128) { __syncthreads(); }
        difference[idx] = predicted[idx] - actual[idx];
    }
}
