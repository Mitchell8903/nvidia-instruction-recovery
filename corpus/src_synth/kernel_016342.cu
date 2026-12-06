// task: Schedule agent actions with a variable time step (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   action_buffer[output]: Output buffer for actions
// bounds: action_buffer size >= gridDim.x * blockDim.x
// launch: 1D grid, 1D block

__device__ float clamp(float value, float min, float max) {
    return fminf(fmaxf(value, min), max);
}

extern "C" __global__ void kernel_entry(float* action_buffer, float time_step, int num_actions) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_actions) {
        return;
    }

    // Simulate agent action based on time step
    float action = time_step * (idx + 1);  // oob_read here: accessing a[idx+1]
    action = clamp(action, 0.0f, 1.0f);

    action_buffer[idx] = action;
}
