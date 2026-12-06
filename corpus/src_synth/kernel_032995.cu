// task: Apply a sequence of `k` random single-qubit gates (complex<float>, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   k - number of gates (int), gates - pointer to array of complex floats (float2*), state - pointer to qubit state (float2*)
// bounds: 1 <= k <= 1024, gates points to at least k elements, state points to a single element
// launch: gridDim.x * blockDim.x >= k

__device__ float2 apply_gate(float2 state, const float2& gate) {
    return make_float2(state.x * gate.x - state.y * gate.y,
                       state.x * gate.y + state.y * gate.x);
}

extern "C" __global__ void kernel_entry(int k, const float2* gates, float2* state) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= k) return;

    float2 current_state = state[0];
    state[0] = current_state; // Removed __syncthreads() here
    current_state = apply_gate(current_state, gates[gid]);
}
