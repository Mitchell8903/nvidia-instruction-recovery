// task: Truncate sequences to a maximum length for float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input array of floats; output: output array of floats; max_length: maximum sequence length
// bounds: input and output arrays have at least gridDim.x * blockDim.x elements each
// launch: one block per element, total blocks equal to the size of the input/output arrays

__device__ float truncate(float value, int max_length) {
    return fminf(value, static_cast<float>(max_length));
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int max_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[idx] = truncate(input[idx], max_length);
    }
}
