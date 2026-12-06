// task: Apply impulse to body velocities and angular velocities simultaneously (float3 linear_impulse, angular_impulse, float dt)
// injection_type: waw_data_race

#include <cuda_runtime.h>

struct Float3 {
    float x, y, z;
};

__device__ Float3 operator+(Float3 a, Float3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

__device__ Float3 operator*(Float3 a, float s) {
    return {a.x * s, a.y * s, a.z * s};
}

extern "C" __global__ void kernel_entry(Float3* linear_vels, Float3* angular_vels, Float3 linear_impulse, Float3 angular_impulse, float dt, int num_bodies) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_bodies) {
        linear_vels[idx].x += linear_impulse.x * dt;  // WAW data race
        linear_vels[idx].y += linear_impulse.y * dt;  // WAW data race
        linear_vels[idx].z += linear_impulse.z * dt;  // WAW data race
    }
}
