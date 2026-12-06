// task: Apply drag force to particles (float3 particle_vel, float drag_coeff, float particle_radius)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float3 apply_drag(float3 vel, float drag_coeff, float radius) {
    float factor = drag_coeff * radius;
    return make_float3(-factor * vel.x, -factor * vel.y, -factor * vel.z);
}

extern "C" __global__ void kernel_entry(float3* particle_vel, float drag_coeff, float particle_radius) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Missing barrier here
    particle_vel[idx] = apply_drag(particle_vel[idx], drag_coeff, particle_radius);
}
