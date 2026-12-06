// task: Propagate `int` event to neighbor agents, scheduling new events in global array
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   srcEvent - pointer to source event int
// bounds: gridDim.x * blockDim.x <= total agents, blockIdx.x * blockDim.x + threadIdx.x is valid agent index
// launch: 1D launch with sufficient threads to cover all agents

__device__ void scheduleNewEvents(int* events, const int* srcEvent, long long agentIndex) {
    if (agentIndex < 0 || agentIndex >= gridDim.x * blockDim.x) return;

    // Example neighbor propagation
    if (agentIndex > 0) {
        atomicAdd(&events[(agentIndex - 1)], *srcEvent);
    }
    if (agentIndex < gridDim.x * blockDim.x - 1) {
        atomicAdd(&events[(agentIndex + 1)], *srcEvent);
    }

    // Missing __syncthreads() to separate the read and write phases
}

extern "C" __global__ void kernel_entry(int* events, const int* srcEvents) {
    long long agentIndex = blockIdx.x * blockDim.x + threadIdx.x;

    // Propagate event to neighbors
    scheduleNewEvents(events, srcEvents, agentIndex);

    __syncthreads();
}
