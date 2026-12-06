// task: Generate 192-bit random number for an ephemeral key using PCG (global state, batched)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rng_state: pointer to global RNG state
// bounds: rng_state points to valid memory for at least 4 consecutive long longs
// launch: grid-stride loop with block size >= 128

__device__ void pcg_step(long long *state) {
    long long oldstate = state[0];
    long long inc = state[3];
    state[0] = oldstate * 6364136223846793005LL + inc;
    long long xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
    long long rot = oldstate >> 59u;
    state[2] = xorshifted >> rot | xorshifted << (64u - rot);
}

__device__ void pcg_random(long long *rng_state, long long *result) {
    pcg_step(rng_state);
    result[0] = rng_state[2];
    result[1] = rng_state[3];
}

extern "C" __global__ void kernel_entry(long long *rng_state, long long *out, int num_keys) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keys) return;

    pcg_random(&rng_state[idx], &out[idx * 2]); // OOB read: rng_state[idx+1]
}
