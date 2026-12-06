// task: Update velocities using a velocity-dependent friction (float3).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vel_ptr (float3*): Pointer to velocity array, 
//        friction_ptr (float*: Pointer to friction array),
//        num_particles (int): Number of particles,
// bounds: num_particles > 0
// launch: gridDim.x * blockDim.x >= num_particles

__device__ float3 apply_friction(float3 vel, float friction) {
    return make_float3(vel.x - friction * vel.x,
                        vel.y - friction * vel.y,
                        vel.z - friction * vel.z);
}

extern "C" __global__ void kernel_entry(float3* vel_ptr, float* friction_ptr, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_particles) {  // Injection: change to if (idx <= num_particles)
        float3& vel = vel_ptr[idx];
        float friction = friction_ptr[idx];

        vel = apply_friction(vel, friction);
    }
}
