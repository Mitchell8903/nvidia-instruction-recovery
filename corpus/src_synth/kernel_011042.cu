// task: Project int32 column to new int32 array.
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input array, dst: output array, n: number of elements
// bounds: n must be non-negative
// launch: grid-stride loop, n <= 1024*1024*1024

extern "C" __global__ void kernel_entry(const int* src, int* dst, long long n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = src[idx];
    }
}
