// task: Compute element-wise derivative of Swish (float32).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input (input array), output (output array), size (number of elements)
// bounds: 0 <= i < size for all accesses to input and output
// launch: grid-stride loop, block size should be a multiple of the number of elements

__device__ float swish_derivative(float x) {
    return x * (1.0f + expf(-x)) / (expf(-x) + 1.0f);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, size_t size) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= size) { // out-of-bounds write here
        output[i] = swish_derivative(input[i]);
    }
}
