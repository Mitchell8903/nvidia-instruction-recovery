// task: Generate a random mask for dropout (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, const float* mask, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) {
        return;
    }

    if (threadIdx.x % 2 == 0) { // Introduce divergence
        __syncthreads();
    }

    output[idx] = input[idx] * mask[idx];
}
