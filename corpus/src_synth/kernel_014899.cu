// task: Generate random numbers using XORWOW algorithm (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args: seed: initial seed for each thread, state_size: size of the state array
// bounds: seed must be a valid int, state_size must be a power of 2 and multiple of 8
// launch: one block per multiprocessor

__device__ uint xorwow_next_state(uint *state) {
    uint next = state[0];
    next ^= (next << 5);
    next ^= (next >> 12);
    return next;
}

__device__ uint xorwow_generate(uint *state, int index) {
    uint s0 = state[index];
    uint s1 = state[(index + 3) & 7];
    uint s2 = state[(index + 5) & 7];
    uint s3 = state[(index + 7) & 7];
    uint s4 = state[(index + 9) & 7];
    uint t0 = s0 ^ (s0 << 18);
    s0 = s1;
    s1 = s2;
    s2 = s3;
    s3 = s4;
    s4 = s4 ^ (s4 >> 11);
    state[index] = s4 ^ t0 ^ (t0 << 7);
    return state[index];
}

extern "C" __global__ void kernel_entry(int *output, uint *state, int seed) {
    extern __shared__ uint shared_state[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (tid < 8) {
        shared_state[tid] = xorwow_next_state(state + tid);
    }
    __syncthreads();

    for (long long i = 0; i <= gridDim.x * blockDim.x; i += gridDim.x * blockDim.x) { // OOB READ
        int local_idx = idx + i;
        if (local_idx >= gridDim.x * blockDim.x) break;

        output[local_idx] = xorwow_generate(shared_state, tid);
    }
}
