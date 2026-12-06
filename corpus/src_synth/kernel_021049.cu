// task: Update state of a finite state machine environment (int, lookup table in constant memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   envState: current state of the environment (input/output), lut: lookup table for transitions
// bounds: envState is within [0, MAX_ENV_STATES], lut is a valid lookup table
// launch: 1 block with one thread per state

#define MAX_ENV_STATES 256

__constant__ int lut[MAX_ENV_STATES];

extern "C" __global__ void kernel_entry(int* envState) {
    const int state = blockIdx.x * blockDim.x + threadIdx.x;

    if (state <= MAX_ENV_STATES) { // Introduce out-of-bounds write by changing '<' to '<='
        int newState = lut[state];
        envState[state + 1] = newState; // Shift write index by +1
    }
}
