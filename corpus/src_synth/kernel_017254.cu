// task: Apply directional wind force to particles (float3 particle_pos, float3 wind_direction, float wind_strength)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particle_pos - 3 floats representing the position of each particle
//         wind_direction - 3 floats representing the direction of the wind
//         wind_strength - float representing the strength of the wind
// bounds: none (assumes input arrays are large enough for grid size)
// launch: grid-stride loop, one block per particle

extern "C" __global__ void kernel_entry(float* particle_pos, const float3 wind_direction, const float wind_strength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Accessing global memory out-of-bounds
    float3 pos = make_float3(particle_pos[idx * 3], particle_pos[idx * 3 + 1], particle_pos[idx * 3 + 2]);

    // Compute wind force
    float wind_force_x = wind_direction.x * wind_strength;
    float wind_force_y = wind_direction.y * wind_strength;
    float wind_force_z = wind_direction.z * wind_strength;

    // Apply wind force to position
    pos.x += wind_force_x;
    pos.y += wind_force_y;
    pos.z += wind_force_z;

    // Store updated position back to global memory
    particle_pos[idx * 3] = pos.x;
    particle_pos[idx * 3 + 1] = pos.y;
    particle_pos[idx * 3 + 2] = pos.z;
}
