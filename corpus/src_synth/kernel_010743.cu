// task: Generate uniform random numbers (double, Xoroshiro128+)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rng_state: Pointer to the RNG state (long long*), output: Pointer to store the generated random number (double*)
// bounds: rng_state is a valid pointer; output is a valid pointer
// launch: Any grid/block size, ensures proper memory access and synchronization
extern "C" __global__ void kernel_entry(long long *rng_state, double *output) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int stride = blockDim.x * gridDim.x;

    for (unsigned int i = tid; i <= 1000000; i += stride) { // Change to 'i <= 1000000'
        // Xoroshiro128+ state update
        long long s0 = rng_state[i];
        long long s1 = rng_state[i + 1];
        long long result = s0 * 5;
        s0 ^= s0 >> 7;
        s0 *= 9;
        s0 ^= s0 >> 13;
        s1 ^= s1 << 17;
        s1 ^= s1 >> 45;
        rng_state[i] = s1;
        rng_state[i + 1] = s0;

        // Transform to double in [0, 1)
        output[i] = (result & 0xFFFFFFFFFFFFFFFFULL) / 9007199254740992.0; // Change to 'output[i + 1]'
    }
}
