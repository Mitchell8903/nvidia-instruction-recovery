// task: Convert double precision array to single precision (float, element-wise cast)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input double precision array, output: pointer to output float precision array, length: number of elements in the arrays
// bounds: input and output arrays are valid pointers; length is non-negative
// launch: grid-stride loop with explicit bounds checking

__device__ __forceinline__ float d2f(double d) {
    return static_cast<float>(d);
}

extern "C" __global__ void kernel_entry(double* input, float* output, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    output[idx] = d2f(input[idx]);
}
