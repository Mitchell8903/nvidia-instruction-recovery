// task: Reset individual agent state after episode end (float, int, in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   states - float* - pointer to array of agent states
// bounds: N >= 1, states is valid for at least N elements
// launch: grid-stride loop with block size of at least N

extern "C" __global__ void kernel_entry(float* states, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        states[idx] = 0.0f; // Reset state to zero
    }
}
