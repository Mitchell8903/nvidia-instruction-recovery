// task: Uniform crossover on half chromosomes, using fast __byte_perm for byte-level gene swaps.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dst (output), src1 (input), src2 (input), mask (input)
// bounds: dst, src1, src2, mask must be of the same size and aligned to char boundary
// launch: grid stride loop, one thread per byte
extern "C" __global__ void kernel_entry(char* dst, const char* src1, const char* src2, const char* mask) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) / sizeof(char);
    if (idx < gridDim.x * blockDim.x / sizeof(char)) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        dst[idx] = __byte_perm(src1[idx], src2[idx], mask[idx]);
    }
}
