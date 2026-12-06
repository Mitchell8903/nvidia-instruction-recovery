// task: Apply a hard tanh activation (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input data array, output: output data array, size: number of elements in the array
// bounds: size > 0
// launch: grid-stride loop with block size 256

__device__ float hard_tanh(float x) {
    if (x < -1.0f) return -1.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = hard_tanh(input[idx]);
}
