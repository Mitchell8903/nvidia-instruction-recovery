// task: Update world-model state using a transition function (int8, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   old_state: input state (int8), new_state: output state (float)
// bounds: old_state and new_state must be valid pointers; no size bounds provided
// launch: grid stride loop, each thread processes one element of the state

__device__ float transition_function(int8_t old_state) {
    // Example transition function: simple linear transformation
    return static_cast<float>(old_state) * 1.5f;
}

extern "C" __global__ void kernel_entry(const int8_t* old_state, float* new_state, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }

    // Load shared memory
    __shared__ int8_t s_old_state[256];
    s_old_state[threadIdx.x] = old_state[idx];
    if (threadIdx.x < 128) { __syncthreads(); } // Introduce barrier divergence

    // Apply transition function and store result
    new_state[idx] = transition_function(s_old_state[threadIdx.x]);
}
