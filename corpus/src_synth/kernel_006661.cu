// task: Update positions using a custom explicit time integration scheme (float3).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dt - float: time step
// bounds: none
// launch: 1D grid, 1 block
extern "C" __global__ void kernel_entry(float* positions, const float3* velocities, int numParticles, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numParticles) return;

    float4 pos4 = make_float4(positions[idx * 3], positions[idx * 3 + 1], positions[idx * 3 + 2], 0.0f);
    float4 vel4 = make_float4(velocities[idx].x, velocities[idx].y, velocities[idx].z, 0.0f);

    pos4.x += dt * vel4.x;
    pos4.y += dt * vel4.y;
    pos4.z += dt * vel4.z;

    positions[idx * 3] = pos4.x; // WAW race here
    positions[idx * 3 + 1] = pos4.y;
    positions[idx * 3 + 2] = pos4.z;
}
