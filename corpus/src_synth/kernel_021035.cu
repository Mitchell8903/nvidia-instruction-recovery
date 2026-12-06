// task: Compute state hash for lookup in large state space (long long, bit manipulation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   state: pointer to the state array of long long values
// bounds: gridDim.x * blockDim.x = number of states
// launch: N/A

extern "C" __global__ void kernel_entry(long long* state) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    long long hash = 0;
    for (int i = sizeof(state[idx]) / sizeof(long long); i > 0; --i) {
        hash ^= state[idx] >> (8 * (i - 1));
    }

    // Move the synchronization barrier before the write
    __syncthreads();
    state[idx] = hash;
}
