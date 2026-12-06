// task: Update vehicle states using stream compaction for active vehicles (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_states: input vehicle states (float*), out_states: output vehicle states (float*), active_mask: mask indicating active vehicles (char*)
// bounds: in_states and out_states must have at least gridDim.x * blockDim.x elements. active_mask has the same size as in_states.
// launch: 1D launch, with number of blocks equal to the number of elements.

extern "C" __global__ void kernel_entry(float* in_states, float* out_states, char* active_mask) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {  // Removed synchronization barrier
        if (active_mask[idx] != 0) {
            out_states[idx] = in_states[idx];
        }
    }
}
