// task: Scalar quantization of 8x8 DCT coefficients (float to int, uniform step, global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to 64 floats representing 8x8 DCT coefficients
// bounds: none
// launch: block width and height must be at least 1 and at most 8

__device__ int quantize(float value, float step) {
    return __float2int_rn(value / step);
}

extern "C" __global__ void kernel_entry(float *input, int *output, float step) {
    long long idx = blockIdx.y * blockDim.y * gridDim.x * blockDim.x + 
                    blockIdx.x * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    
    if (idx >= 64) return;

    output[idx] = quantize(input[idx + 1], step); // OOB read
}
