// task: Generate uniform float numbers (Xorshift32) for a fixed range [A, B] per thread.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ unsigned xorshift32(unsigned *x) {
    *x ^= *x << 13;
    *x ^= *x >> 17;
    *x ^= *x << 5;
    return *x;
}

extern "C" __global__ void kernel_entry(float *output, float A, float B) {
    unsigned seed = (unsigned)(blockIdx.x * blockDim.x + threadIdx.x);
    unsigned x = seed;
    int range = (int)((B - A) * 1.0f / 32768.0f);
    for (int i = blockIdx.x; i <= gridDim.x * blockDim.x; i += blockDim.x * gridDim.x) { // oob_write vulnerability
        float random_float = ((xorshift32(&x) & 0xFFFF) / 65535.0f) * range + A;
        output[i] = random_float;
    }
}
