// task: In-place element-wise square for float32
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input array, output: pointer to output array, size: number of elements
// bounds: 0 <= i < size
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = input[idx] * input[idx];
}
