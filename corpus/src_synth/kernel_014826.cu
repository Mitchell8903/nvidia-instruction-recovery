// task: Generate uniform float numbers (Xorshift32) for generating random angles for rotations.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ unsigned xorshift32(unsigned *x) {
    unsigned x1 = *x;
    x1 ^= x1 << 13;
    x1 ^= x1 >> 17;
    x1 ^= x1 << 5;
    *x = x1;
    return x1;
}

__device__ float random_angle(unsigned *x, unsigned seed) {
    unsigned val = xorshift32(x);
    val += seed;
    return (val % (360 * 65536)) / (float)(360 * 65536);
}

extern "C" __global__ void kernel_entry(float *output, unsigned *x, unsigned seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[idx] = random_angle(x, seed); // Original line
    output[idx + 1] = random_angle(x, seed); // Injected out-of-bounds write
}
