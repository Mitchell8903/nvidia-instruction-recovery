// task: Update particle velocities using a randomized impulse (float3, Monte Carlo).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos:       pointer to positions of particles (float3)
//         vel:       pointer to velocities of particles (float3)
//         impulse:   pointer to random impulses (float3)
//         N:         number of particles
// bounds: N > 0, pos, vel, impulse are valid pointers
// launch: grid-stride loop over all particles

extern "C" __global__ void kernel_entry(float3* pos, float3* vel, float3* impulse, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Bounds check
    if (idx < 0 || idx >= N) return;

    // Update velocity with impulse
    vel[idx].x = impulse[idx].x;  // Non-atomic write instead of atomicAdd
    vel[idx].y = impulse[idx].y;
    vel[idx].z = impulse[idx].z;
}
