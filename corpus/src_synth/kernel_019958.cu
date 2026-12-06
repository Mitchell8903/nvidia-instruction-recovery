// task: Count set bits in an integer using `__popc` for bitmasks (int).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input - 32-bit integer to count set bits of
// bounds: none
// launch: grid-stride loop, any grid/block size
extern "C" __global__ void kernel_entry(int* output, const int* input) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only one thread should execute

    if (threadIdx.x % 2 == 0) { // Divergent branch
        __syncthreads();
    }
    *output = __popc(*input);
}
