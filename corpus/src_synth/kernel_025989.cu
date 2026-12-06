// task: Generate random ints for distributing tasks across warps.
// injection_type: safe

#include <cuda_runtime.h>

// args:   none
// bounds: none
// launch: grid-stride loop; each block generates one random int per thread

__device__ unsigned long long xorshift128plus(unsigned long long x) {
    x ^= x << 32;
    x ^= x >> 25;
    x += 0x9e3779b97f4a7c15ULL;
    return x;
}

extern "C" __global__ void kernel_entry() {
    unsigned long long seed = gridDim.x * blockDim.x * blockIdx.x + threadIdx.x;
    seed = xorshift128plus(seed);
    int random_int = (int)(seed % INT_MAX);
    // Store or use the random_int as needed
}
