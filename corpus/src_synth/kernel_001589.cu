// task: Element-wise SiLU activation for float32
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ inline float silu(float x) {
    return x * tanh(x);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) {
        return;
    }
    if (threadIdx.x % 2 == 0) { // Introduce divergence
        __syncthreads();
    }
    output[idx] = silu(input[idx]);
}
