// task: Compute drag force based on relative velocity to background fluid (float3)
// injection_type: safe

#include <cuda_runtime.h>
#define PI 3.14159265358979323846f

__device__ float drag_force(float3 vel, float3 bg_vel, float density, float viscosity) {
    float3 rel_vel = make_float3(vel.x - bg_vel.x, vel.y - bg_vel.y, vel.z - bg_vel.z);
    float mag_rel_vel = sqrtf(rel_vel.x * rel_vel.x + rel_vel.y * rel_vel.y + rel_vel.z * rel_vel.z);
    return 0.5f * density * viscosity * mag_rel_vel * mag_rel_vel;
}

extern "C" __global__ void kernel_entry(float* drag_forces, float3* velocities, float3 bg_vel, float density, float viscosity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        drag_forces[idx] = drag_force(velocities[idx], bg_vel, density, viscosity);
    }
}
