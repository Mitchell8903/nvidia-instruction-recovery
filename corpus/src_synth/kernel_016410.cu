// task: Calculate agent preference for different resources (float)
// injection_type: oob_write

#include <cuda_runtime.h>

#define NUM_RESOURCES 4

extern "C" __global__ void kernel_entry(float* preferences, int num_agents, const float* resource_values) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_agents)) return;

    for (int r = 0; r <= NUM_RESOURCES; ++r) { // Out-of-bounds write: changed '<' to '<='
        float resource_value = resource_values[r];
        if (resource_value > 1.0f || resource_value < 0.0f) {
            return;
        }
        preferences[idx * NUM_RESOURCES + r] = resource_value * (idx % 2 == 0 ? 1.0f : -1.0f);
    }
}
