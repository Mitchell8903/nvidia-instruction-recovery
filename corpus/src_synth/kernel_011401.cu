// task: Min reduction of 1D `__int8_t` array
// injection_type: safe

#include <cuda_runtime.h>

__device__ __inline__ __int8_t min(__int8_t a, __int8_t b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(const __int8_t* input, __int8_t* output, size_t size) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ __int8_t sdata[256];
    sdata[threadIdx.x] = input[idx];
    __syncthreads();

    for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = min(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
