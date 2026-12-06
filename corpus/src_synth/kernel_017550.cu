// task: Update robot internal state (e.g., joint velocities) based on control inputs (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void update_state(float* state, float* input, int idx) {
    if (idx >= 0 && idx <= 1024) {  // Change from < to <= to introduce an out-of-bounds read
        // Example update: state[idx] += input[idx % 512];
        state[idx] += input[idx % 512];
    }
}

extern "C" __global__ void kernel_entry(float* state_ptr, float* input_ptr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    update_state(state_ptr, input_ptr, idx);
}
