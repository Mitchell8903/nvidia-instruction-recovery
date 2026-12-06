// task: Update `double` cloud ice crystal habit distribution.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* cloud_ice_habit, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Example operation: update each particle's habit distribution
    cloud_ice_habit[idx] += 0.1f; // Simulate some change in habit distribution
}
