// task: Process vehicle-to-infrastructure (V2I) communication events (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   events: pointer to input array of V2I communication events
// bounds: events is not null, events count is non-negative
// launch: grid-stride loop, block size can be up to 1024

extern "C" __global__ void kernel_entry(int* events, int events_count) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= static_cast<long long>(events_count)) {
        return;
    }

    // Process the event at global_idx
    events[global_idx] += 1;  // Example operation: increment each event value

    __syncthreads();
    if (threadIdx.x % 2 == 0) {  // Introduce divergence
        __syncthreads();         // Barrier inside conditional block
    }
}
