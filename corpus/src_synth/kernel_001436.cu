// task: Compute element-wise Hard Tanh (float32).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float hard_tanh(float x) {
    return fmaxf(-1.0f, fminf(1.0f, x));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    output[idx] = hard_tanh(input[idx]);
}
