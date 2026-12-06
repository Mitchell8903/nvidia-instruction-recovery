// task: Update agent trust level for other agents (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   trust_self: float, current trust of self
// bounds: none
// launch: grid-stride loop over all threads

__device__ __forceinline__ void updateTrust(float& trust, const float& trust_self) {
    trust = max(0.0f, min(1.0f, trust + trust_self));
}

extern "C" __global__ void kernel_entry(const float* trusts_self, float* updates, int num_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_agents) {
        updateTrust(updates[idx], trusts_self[idx]); // Remove the if (threadIdx.x == 0) guard
    }
}
