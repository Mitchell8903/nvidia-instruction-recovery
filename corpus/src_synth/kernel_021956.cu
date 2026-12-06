// task: Generate random int numbers for permutation initialization.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   n - number of elements in the permutation array
// bounds: n > 0 and n <= 1024 * 1024
// launch: grid-stride loop, block size 256

__device__ int random_int(int seed) {
    return seed + __umulhi(seed, 18193) + 1937;
}

extern "C" __global__ void kernel_entry(int* permutation, int n, unsigned long long seed) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int offset = bid * blockDim.x;

    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        if (i <= n) permutation[i] = seed + random_int(i); // Out-of-bounds write
    }
}
