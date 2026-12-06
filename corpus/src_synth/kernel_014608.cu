// task: Generate uniform double numbers (Xorshift64*) per thread to global memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: initial seed for Xorshift64* algorithm, output: pointer to global memory where results will be stored
// bounds: gridDim.x * blockDim.x must be <= size of double array pointed by output
// launch: kernel must be launched with at least one thread

extern "C" __global__ void kernel_entry(unsigned long long seed, double* output) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long state = seed ^ tid;

    for (int i = 0; i <= 10; ++i) { // Out-of-bounds read: loop upper-bound is one past the end
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
    }

    output[tid] = double(state) / double(ULLONG_MAX);
}
