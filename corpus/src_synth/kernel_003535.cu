// task: Generate random numbers using a Tausworthe generator (uint, bitwise ops)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seed: initial seed value for the generator
// bounds: seed must be non-zero
// launch: grid-stride loop over x and y dimensions

extern "C" __global__ void kernel_entry(unsigned int* output, unsigned long long seed) {
    unsigned long long local_seed = seed;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    for (int i = 0; i < 1024; ++i) {
        output[idx * 1024 + i] = (unsigned int)(local_seed); // OOB write: remove bounds check
        local_seed = ((local_seed ^ (local_seed << 13)) ^ (local_seed >> 17)) ^ (local_seed << 5);
    }
}
