// task: Element-wise GELU activation for float32
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input (input array of floats), output (output array of floats), n (number of elements)
// bounds: n > 0, input and output arrays are at least n floats long
// launch: grid-stride loop with shared memory for efficiency

__device__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanh(sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[idx] = gelu(input[idx]);
}
