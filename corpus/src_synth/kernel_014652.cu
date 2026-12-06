// task: Generate uniform float numbers (Xoroshiro128+) with double precision intermediate calculations.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: 32-bit seed value for the random number generator
// bounds: seed must be non-zero
// launch: grid stride loop; block size must be 1
extern "C" __global__ void kernel_entry(unsigned int* seed) {
    unsigned int s = seed[threadIdx.x];
    __shared__ unsigned long long ss[2];

    if (threadIdx.x == 0) {
        ss[0] = s;
        ss[1] = s ^ ((s << 5) | (s >> 27));
    }
    __syncthreads();

    for (long long i = blockIdx.x; i < 2 * blockDim.x; i += gridDim.x) {
        unsigned long long s0 = ss[0];
        unsigned long long s1 = ss[1];

        // Xoroshiro128+ algorithm
        unsigned long long result = s0 + s1;
        s0 ^= s1;
        s1 = (s1 << 55) | (s1 >> 7);
        s1 ^= s0 ^ (s0 << 14);

        ss[0] = s0;
        ss[1] = s1;

        // Store the result as a double
        float f = __int_as_float(result);
        unsigned int* ptr = reinterpret_cast<unsigned int*>(&f);
        *ptr = __float_as_int(f);
    }
}
