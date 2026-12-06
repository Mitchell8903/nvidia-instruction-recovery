// task: Apply a custom piecewise linear activation function (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input data array, output: Output data array, size: Number of elements
// bounds: size > 0
// launch: grid-stride loop over the entire range

__device__ float piecewise_linear(float x) {
    if (x <= -1.0f) return -2.0f * x;
    if (x <= 1.0f) return x;
    return 2.0f * (x - 1.0f);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // WAW race: multiple threads write to the same memory address
        output[idx] = piecewise_linear(input[idx]);  // Plain non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    }
}
