// task: Clip values in an array to a min/max range (float, fminf/fmaxf)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clip(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size, float min, float max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size && threadIdx.x % 2 == 0) {
        output[idx] = clip(input[idx], min, max);
        __syncthreads();
    }
}
