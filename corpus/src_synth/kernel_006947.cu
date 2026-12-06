// task: Update particle positions and velocities simultaneously for Velocity Verlet (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* acc, float dt, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds guard to introduce out-of-bounds read
    if (idx <= numParticles) {  // Change "<" to "<="

        // Velocity update
        float half_dt_acc = 0.5f * acc[idx] * dt;
        vel[idx] += half_dt_acc;

        // Position update
        pos[idx] += vel[idx] * dt;

        // Acceleration update (not shown here, as it's not part of the given task)
    }
}
