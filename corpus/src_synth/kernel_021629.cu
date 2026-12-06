// task: Evaluate int fitness using `__shfl_xor_sync` for warp-level data distribution.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input integer array, n: size of the array
// bounds: n > 0, x is valid on all threads in the block
// launch: grid-stride loop with block size 32

__device__ int shuffle_xor(int x) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        x ^= __shfl_xor_sync(0xFFFFFFFF, x, mask);
    }
    return x;
}

extern "C" __global__ void kernel_entry(int* x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injected oob_write vulnerability
        x[idx] = shuffle_xor(x[idx]);
    }
}
