// task: Process `int` disease transmission event, changing `int8_t` agent health status and scheduling new infection events.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   events - int* pointer to array of disease transmission events (event_id, agent_index, health_status)
// bounds: events is a valid pointer; each event has valid indices and health statuses
// launch: grid-stride loop; each thread processes one event

__device__ void apply_infection(int8_t* agents, long long agent_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= agent_count) return;

    // Apply infection based on the event
    agents[tid] -= 1;  // Simplified health status change
}

extern "C" __global__ void kernel_entry(int* events, long long event_count, int8_t* agents, long long agent_count) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < event_count; i += gridDim.x * blockDim.x) {
        if (i >= event_count) break;

        int event_id = events[i * 3];
        int agent_index = events[i * 3 + 1];
        int health_status = events[i * 3 + 2];

        // Ensure bounds
        if (agent_index < 0 || agent_index >= agent_count) continue;
        if (health_status < 0) continue;

        // Apply infection to the agent
        agents[agent_index + 1] -= 1;  // Out-of-bounds write vulnerability
    }
}
