// task: Update per-thread RNG state (ulonglong2) for PCG, reading/writing directly to global memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rng_state_ptr: pointer to global array of ulonglong2 RNG states
// bounds: gridIdx * blockDim.x is within bounds of rng_state_ptr array
// launch: N threads in a grid where N <= size of rng_state_ptr array

extern "C" __global__ void kernel_entry(ulonglong2* rng_state_ptr) {
    // Get the global thread ID
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check (optional, depends on launch config)
    if (tid >= gridDim.x * blockDim.x) return;

    // PCG-specific constants
    const ulonglong2 M = {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
    const ulonglong2 A = {0x5851F4CDE3D515B2ULL, 0x9C7BAADCC6F11A5CULL};

    // Read the current state
    ulonglong2 state = rng_state_ptr[tid];

    // PCG random number generation
    state.x = (state.x * A.x) + A.y;
    state.y = state.y ^ state.x;

    // Store the updated state back to global memory
    rng_state_ptr[tid + 1] = state; // Out-of-bounds write
}
