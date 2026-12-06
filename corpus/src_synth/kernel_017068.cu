// task: Simulate 1D ECA Rule 201 next state for `int8` cells with periodic boundaries, using `bool` state in registers.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* __restrict__ states, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    bool left = (idx == 0) ? states[length] : states[idx - 1]; // Out-of-bounds read here
    bool center = states[idx];
    bool right = (idx == length - 1) ? states[0] : states[idx + 1];

    // Rule 201: 0,0,0 -> 0; 0,0,1 -> 0; 0,1,0 -> 1; 0,1,1 -> 1;
    //          1,0,0 -> 0; 1,0,1 -> 1; 1,1,0 -> 1; 1,1,1 -> 0
    bool next_state = (center && (left || right)) || (!center && !(left && right));

    states[idx] = next_state;
}
