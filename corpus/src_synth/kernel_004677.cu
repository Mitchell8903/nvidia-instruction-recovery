// task: Sort `int` array by absolute value using Radix sort with custom key conversion
// injection_type: safe

#include <cuda_runtime.h>
#define RADIX_BITS 4
#define RADIX_SIZE (1 << RADIX_BITS)
#define RADIX_MASK (RADIX_SIZE - 1)

__device__ int getKey(int value) {
    return abs(value);
}

extern "C" __global__ void kernel_entry(int* keys, int* values, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        keys[idx] = getKey(values[idx]);
    }
}
