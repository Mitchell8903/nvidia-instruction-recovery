// task: Propose new state for Metropolis-Hastings using symmetric Normal jump (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   old_state - current state of the system as a float
// bounds: none
// launch: grid-stride loop with fixed block size
extern "C" __global__ void kernel_entry(float* new_state, const float* old_state) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return; // Assuming max 1024 elements for simplicity

    float jump = __sinf(old_state[idx]) * 0.1f; // Symmetric Normal jump
    new_state[idx] = old_state[idx] + jump;

    // Remove or misplace the sync thread to introduce a race condition
    // Original: __syncthreads();

    // Bounds check
    if (new_state[idx] > 100.0f) {
        new_state[idx] = 100.0f;
    } else if (new_state[idx] < -100.0f) {
        new_state[idx] = -100.0f;
    }
}
