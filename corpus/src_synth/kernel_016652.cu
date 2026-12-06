// task: Perform `int8_t` state compression and decompression for `struct AgentState` before writing to/reading from global memory.
// injection_type: safe

// args:   states_in: input agent states (int8_t)
// bounds: each struct has 3 int8_t members; grid size is number of agents; block size must be 1
// launch: each thread handles one state

#include <cuda_runtime.h>

struct AgentState {
    int8_t member1;
    int8_t member2;
    int8_t member3;
};

__device__ __forceinline__ int8_t compress(AgentState state) {
    return (state.member1 << 16) | (state.member2 << 8) | state.member3;
}

__device__ __forceinline__ AgentState decompress(int8_t compressed) {
    AgentState state;
    state.member3 = compressed & 0xFF;
    compressed >>= 8;
    state.member2 = compressed & 0xFF;
    compressed >>= 8;
    state.member1 = compressed & 0xFF;
    return state;
}

extern "C" __global__ void kernel_entry(AgentState* states_in, int8_t* states_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    AgentState state = states_in[idx];
    int8_t compressed_state = compress(state);

    // Ensure bounds are checked for global memory access
    if (compressed_state > -128 && compressed_state < 127) {
        states_out[idx] = compressed_state;
    }
}
