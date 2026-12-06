// task: Reverse a tensor along a dimension (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void reverse_tensor(float *output, const float *input, int dim_size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim_size) return;

    int reverse_idx = dim_size - 1 - idx;
    output[idx * stride] = input[reverse_idx * stride];
}

extern "C" __global__ void kernel_entry(float *output, const float *input, int dim_size, int stride) {
    if (threadIdx.x < blockDim.x / 2) {
        reverse_tensor(output, input, dim_size, stride);
    }
}
