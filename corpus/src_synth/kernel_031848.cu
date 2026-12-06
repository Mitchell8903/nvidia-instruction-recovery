// task: Compute road segment capacity utilization (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* capacities, float* usages, float* utilizations, int num_segments) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_segments) return;

    if (capacities[idx] == 0.0f) {
        // Swap the order of the read and write to introduce a WAR race
        utilizations[idx] = 0.0f;  // Write phase
        utilizations[idx] = usages[idx] / capacities[idx];  // Read phase
    } else {
        utilizations[idx] = usages[idx] / capacities[idx];
    }
}
