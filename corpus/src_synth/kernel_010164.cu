// task: Copy path data (float) from one global memory buffer to another, coalesced.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src (source buffer), dst (destination buffer), N (number of elements)
// bounds: 0 <= i < N for all global memory accesses
// launch: 1D grid, 1D block with size 256

extern "C" __global__ void kernel_entry(float* src, float* dst, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) { // Change to out-of-bounds write
        dst[idx] = src[idx];
    }
}
