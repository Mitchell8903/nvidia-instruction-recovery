// task: Generate uniform float numbers (Xoroshiro128+) and pack into int2 or longlong2 for storage efficiency.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: initial seed, size: number of values to generate
// bounds: seed must be a valid unsigned 64-bit integer, size > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(unsigned long long *seed, int2 *output) {
    unsigned long long s[2];
    s[0] = seed[blockIdx.x + blockIdx.y * gridDim.x];
    s[1] = 0x8a5cd789635dcbf1ULL;

    __syncthreads();

    for (long long i = threadIdx.x; i < blockDim.x * gridDim.x; i += blockDim.x) {
        unsigned long long x = s[0];
        unsigned long long y = s[1];
        unsigned long long z = x ^ (x << 23);
        s[0] = y ^ (y << 17) ^ (z >> 7);
        s[1] = z ^ (z << 45) ^ (s[0] >> 18);

        output[i].x = __float_as_int((x + y) * 2.3283064365386963e-10f);
        output[i].y = __float_as_int((z + s[1]) * 2.3283064365386963e-10f);
    }
}
