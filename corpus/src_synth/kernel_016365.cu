// task: Update agent behavior based on global population density (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pop_density: global population density (float)
// bounds: 0 <= pop_density <= 1.0, grid and block sizes are positive integers
// launch: Kernel is launched with a single block and grid size equal to the number of agents

extern "C" __global__ void kernel_entry(float* pop_density) {
    const int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure we do not go out of bounds
    if (agent_idx >= gridDim.x * blockDim.x) {
        return;
    }

    // Update agent behavior based on population density
    float updated_behavior = 0.5f * pop_density[agent_idx];
    // Clamp updated_behavior between 0 and 1
    updated_behavior = fmaxf(0.0f, fminf(updated_behavior, 1.0f));

    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // Barrier divergence introduced here
    }

    // Store the updated behavior back to global memory
    pop_density[agent_idx] = updated_behavior;
}
