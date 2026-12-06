// task: Convert float array to int32 array, rounding to nearest integer.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float array to convert
// bounds: input size is a positive integer
// launch: grid-stride loop, block size should be at least 256

__device__ int32_t round_to_int(float f) {
    return __float2int_rn(f);
}

extern "C" __global__ void kernel_entry(float* input, int32_t* output, int32_t size) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < size && threadIdx.x % 2 == 0) { // Modify this line
        __syncthreads();
    }
    if (global_idx < size) {
        output[global_idx] = round_to_int(input[global_idx]);
    }
}
