// task: Generate uniform float numbers (Xorshift32) per thread to global memory.
// injection_type: oob_write

#include <cuda_runtime.h>

#define XORSHIFT32(a) ((a) ^= (a) << 13, (a) ^= (a) >> 17, (a) ^= (a) << 5)

__device__ float xorshift_to_float(unsigned int seed) {
    unsigned int x = seed;
    if (x == 0) x = 4294967295u; // avoid zero
    return __int_as_float(XORSHIFT32(x));
}

extern "C" __global__ void kernel_entry(unsigned int* seeds, float* output, unsigned int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Out-of-bounds write vulnerability
        output[idx] = xorshift_to_float(seeds[idx]);
    }
}
