// task: Reset particle velocities to zero (float3, in-place).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vel: pointer to float3 array of particle velocities (input/output)
// bounds: grid size matches the number of particles
// launch: grid size must be 1xN where N is a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float3* vel, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numParticles) {  // oob_write: change < to <=
        vel[idx].x = 0.0f;
        vel[idx].y = 0.0f;
        vel[idx].z = 0.0f;
    }
}
