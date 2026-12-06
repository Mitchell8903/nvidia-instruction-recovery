// task: Initialize double population with values from a custom lookup table stored in constant memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dst [output array], lookup [constant lookup table]
// bounds: dst and lookup have the same size, positive size
// launch: gridDim.x * blockDim.x must be at least the size of dst

extern "C" __global__ void kernel_entry(double* dst, const double* lookup) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x && threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    if (idx < blockDim.x * gridDim.x) {
        dst[idx] = lookup[idx];
    }
}
