// task: Perform vectorized element-wise activation using float4 (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input data, output: pointer to output data, count: number of elements
// bounds: input and output pointers are valid for at least 'count' float4 elements each
// launch: gridDim.x * blockDim.x should be a multiple of 4

__device__ float4 activate(float4 val) {
    return make_float4(1.0f / (1.0f + exp(-val.x)), 
                       1.0f / (1.0f + exp(-val.y)), 
                       1.0f / (1.0f + exp(-val.z)), 
                       1.0f / (1.0f + exp(-val.w)));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= count) { // Change this line to introduce out-of-bounds write
        float4 val = ((float4*)input)[idx];
        float4 act = activate(val);
        ((float4*)output)[idx] = act; // This line will write one past the allocated range
    }
}
