// task: Update `int8` compressed `float` tracer field after a chemical reaction step.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input float data, out_data: output int8 compressed float data, size: number of elements
// bounds: size is a positive integer, in_data and out_data are non-null pointers to arrays of size elements
// launch: grid-stride loop with any block configuration

__device__ float decompress(int8_t comp) {
    return __float2int_rn(comp * 1.0f / 127.0f);
}

__device__ int8_t compress(float val) {
    return __float2int_rn(val * 127.0f);
}

extern "C" __global__ void kernel_entry(const float* in_data, int8_t* out_data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        out_data[idx] = compress(in_data[idx]); // Removed the if (threadIdx.x == 0) guard
    }
}
