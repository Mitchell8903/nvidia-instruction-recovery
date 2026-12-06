// task: Reduction of `int8_t` array using `__reduce_sync` and packed `__byte_max`
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int8_t __byte_max(int8_t a, int8_t b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const int8_t* __restrict__ input, int8_t* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    // Initialize shared memory
    __shared__ int8_t sdata[256];
    sdata[threadIdx.x] = input[index];  // OOB read: use 'index' instead of 'threadIdx.x'
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = __byte_max(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
