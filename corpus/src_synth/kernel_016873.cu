// task: Calculate 1D ECA Rule 250 next state for bit-packed `uint` states with periodic boundaries.
// injection_type: safe

#include <cuda_runtime.h>

// args:   state: input bit-packed state, output next state; width: number of bits in state
// bounds: state must be at least 3 bits wide
// launch: gridDim.x * blockDim.x >= width

__device__ bool eca_rule_250(bool a, bool b, bool c) {
    return !(a ^ (b & c));
}

extern "C" __global__ void kernel_entry(uint* state, uint* next_state, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    uint current = state[idx];
    bool a = ((current >> 1) & 0x1);
    bool b = ((current) & 0x1);
    bool c = ((current << 1) & 0x1);

    next_state[idx] = eca_rule_250(a, b, c) ? 0x1 : 0x0;
}
