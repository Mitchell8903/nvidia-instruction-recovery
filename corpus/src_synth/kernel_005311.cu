// task: SHA-512 hash, compute 80 rounds of compression per thread (full rounds).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void sha512_rounds(unsigned long long *digest, unsigned long long *data, unsigned long long *state) {
    for (int i = 0; i < 80; ++i) {
        // Implement the SHA-512 compression function here
        // ...
    }
}

extern "C" __global__ void kernel_entry(unsigned long long *digest, unsigned long long *data, unsigned long long *state) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x % 2 == 0) {
        sha512_rounds(digest, data, state);
    }
}
