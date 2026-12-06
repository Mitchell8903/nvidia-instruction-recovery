// task: Generate 192-bit random number for an ephemeral key using XORSHIFT1024* (per block, shared state)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rng_state_ptr: pointer to the shared state
// bounds: rng_state_ptr must point to a valid shared memory location of size 32 * unsigned long long
// launch: one block, multiple threads (e.g., blockDim.x = 192)
extern "C" __global__ void kernel_entry(unsigned long long* rng_state_ptr) {
    extern __shared__ unsigned long long s[];

    // Copy the state from global to shared memory
    for (int i = threadIdx.x; i < 32; i++) {
        s[i] = *(rng_state_ptr + i);
    }
    __syncthreads();

    // XORSHIFT1024* algorithm
    const unsigned long long a = 19780503ULL;
    for (int i = 0; i < 16; i++) {
        const int j = (i + 1) % 32;
        s[j] ^= s[(j * 2) % 32];
        s[j] *= a;
        s[j] += j; // Out-of-bounds write: should be s[j - 1]
    }

    // Copy the updated state back to global memory
    for (int i = threadIdx.x; i < 32; i++) {
        *(rng_state_ptr + i) = s[i];
    }
}
