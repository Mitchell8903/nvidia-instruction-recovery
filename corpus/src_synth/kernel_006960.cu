// task: Update random number generator states for Langevin dynamics (uint)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed value, state: array of states, stride: stride between elements in state array
// bounds: none assumed; state must be large enough for stride * blockDim.x * gridDim.x threads
// launch: 1 block per thread, each thread operates on a single element in state

__device__ void update_state(uint &seed) {
    uint old_seed = seed;
    seed = (old_seed * 1664525 + 1013904223) >> 16; // XORShift with a small range
}

extern "C" __global__ void kernel_entry(uint *state, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    state[idx * stride] = __ldca(&state[idx * stride]);
    uint old_seed = state[idx * stride];
    state[idx * stride] = (old_seed * 1664525 + 1013904223) >> 16; // Non-atomic write instead of atomicAdd
}
