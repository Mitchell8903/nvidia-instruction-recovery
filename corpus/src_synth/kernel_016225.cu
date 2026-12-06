// task: Update agent position based on a sensed gradient (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos: agent position, grad: gradient, step: learning step size
// bounds: pos is allocated and valid for all threads; grad is shared within block
// launch: 1D grid with num_threads = number of agents

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float *pos, const float *grad, float step, int n_agents) {
    int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_id >= n_agents) return;

    // Ensure bounds safety
    if (agent_id < 0 || agent_id >= n_agents) return;

    __shared__ float grad_shared[1];
    if (threadIdx.x == 0) {
        grad_shared[0] = grad[agent_id];
    }
    __syncthreads();

    float new_pos = pos[agent_id] + step * grad_shared[0]; // Removed atomicAdd, if guard
    new_pos = clamp(new_pos, -1.0f, 1.0f);

    pos[agent_id] = new_pos; // WAW race here
}
