// task: Sigmoid activation, float32, using `fastexp` approximation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input values to apply sigmoid to, output: output sigmoid values
// bounds: input and output arrays must have the same size
// launch: N x 1 block, with N threads

__device__ float fastexp(float x) {
    return __fdividef(1.0f, 1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // WAW data race injection: remove the conditional write
    output[idx] = fastexp(input[idx]);
}
