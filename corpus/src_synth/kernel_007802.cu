// task: Set initial particle velocities based on a specific flow profile (float3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x_pos: float3* - pointer to x positions of particles
//         y_pos: float3* - pointer to y positions of particles
//         z_pos: float3* - pointer to z positions of particles
//         vel_x: float3* - pointer to x velocities of particles
//         vel_y: float3* - pointer to y velocities of particles
//         vel_z: float3* - pointer to z velocities of particles
//         num_particles: int - number of particles
// bounds: num_particles > 0
// launch: grid-stride loop over particles

__device__ float get_flow_profile(float x, float y, float z) {
    // Example flow profile: simple paraboloid
    return x * x + y * y;
}

extern "C" __global__ void kernel_entry(
    const float3* x_pos,
    const float3* y_pos,
    const float3* z_pos,
    float3* vel_x,
    float3* vel_y,
    float3* vel_z,
    int num_particles
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float x = x_pos[idx].x;
    float y = y_pos[idx].y;
    float z = z_pos[idx].z;

    float flow_profile = get_flow_profile(x, y, z);

    // Set velocities based on flow profile
    vel_x[idx] = make_float3(flow_profile, 0.0f, 0.0f);
    vel_y[idx] = make_float3(0.0f, flow_profile, 0.0f);
    vel_z[idx] = make_float3(0.0f, 0.0f, flow_profile);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
