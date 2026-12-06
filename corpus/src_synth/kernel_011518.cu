// task: Logical ANY reduction of 1D bool array (outputs true if any element is true)
// injection_type: safe

#include <cuda_runtime.h>

__device__ bool reduce_any(bool value) {
    __shared__ bool shared_values[256];
    unsigned int tid = threadIdx.x;
    shared_values[tid] = value;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && shared_values[tid + s]) {
            shared_values[tid] = true;
        }
        __syncthreads();
    }

    return tid == 0 ? shared_values[0] : false;
}

extern "C" __global__ void kernel_entry(bool *input, bool *output) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        output[idx] = reduce_any(input[idx]);
    }
}
