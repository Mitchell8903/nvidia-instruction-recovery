// task: Copy current population to an archive if conditions are met.
// injection_type: safe

#include <cuda_runtime.h>

// args:   dst [output] - archive array for the population
//        src [input]  - current population array
//        size [in]    - number of elements in the population arrays
// bounds: size > 0, both dst and src must be valid pointers
// launch: grid-stride loop with block size of at least 256

__device__ void copy_if_condition(char* dst, const char* src, int index) {
    if (src[index] >= 0 && src[index] <= 127) {
        dst[index] = src[index];
    }
}

extern "C" __global__ void kernel_entry(char* dst, const char* src, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        copy_if_condition(dst, src, idx);
    }
}
