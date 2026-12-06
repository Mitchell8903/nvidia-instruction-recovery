// task: Zero out force accumulator array (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* forces, int numParticles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Missing synchronization barrier here
    double f = forces[idx];
    forces[idx] = 0.0;
}
