// task: Float 1D Expander (dynamic range expansion)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input array of floats, output: output array of floats, scale: scaling factor for dynamic range expansion
// bounds: input size is a multiple of blockDim.x, gridDim.x * blockDim.x <= 1024
// launch: kernel_entry<<<gridDim, blockDim>>>(input, output, scale)
extern "C" __global__ void kernel_entry(float* input, float* output, float scale) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x - 1) return;

    float value = input[idx];
    output[idx + 1] = value * scale; // OOB WRITE
}
