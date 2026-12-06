// task: Boolean network state update (int8, bitwise operations)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   state[gridDim.x*blockDim.x]: input state array of int8_t
// bounds: gridDim.x * blockDim.x <= 1024, state is at least gridDim.x * blockDim.x elements long
// launch: one block per state element

extern "C" __global__ void kernel_entry(int8_t* state) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Inject WAW race by removing the atomic operation and serialisation guard
    state[idx] = ~state[idx];
}
