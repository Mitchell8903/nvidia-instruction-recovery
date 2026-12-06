// task: Reverse bits in an integer using `__brev` for hash functions (int).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input integer to reverse bits
// bounds: none
// launch: grid-stride loop, block size does not affect correctness

extern "C" __global__ void kernel_entry(int* output, const int* input) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(gridDim.x * blockDim.x)) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[index] = __brev(input[index]);
    }
}
