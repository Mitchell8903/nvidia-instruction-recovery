// task: Update `half` precision particle positions using `float` velocities.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, float* velocities, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numParticles)) return;

    // Inject WAW data race by removing atomicity
    particles[idx] += velocities[idx];
}
