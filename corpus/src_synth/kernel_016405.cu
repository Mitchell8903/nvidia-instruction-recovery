// task: Agent state transition based on internal timer expiration (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* agent_states,
    int* timers,
    int num_agents,
    int time_step) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    // Access agent state and timer safely
    if (timers[idx] > 0) {
        timers[idx]--;
        if (timers[idx] == 0) {
            // Inject WAW race by replacing atomicAdd with a plain write
            agent_states[idx] = (idx + 1) % 3; // Remove the atomic nature of the write
        }
    }
}
