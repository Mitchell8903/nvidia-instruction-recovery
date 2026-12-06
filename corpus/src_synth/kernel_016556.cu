// task: Apply a `float` force to a `struct Body` in a physics simulation, updating `float3` velocity (global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   force: float force to apply, body: struct Body* array of bodies, num_bodies: int number of bodies
// bounds: num_bodies >= 1, body[i].mass > 0 for all i [0, num_bodies)
// launch: threads per block = 256, blocks per grid = (num_bodies + 255) / 256

struct Body {
    float3 position;
    float3 velocity;
    float mass;
};

__device__ float3 add_force(float3& v, float f) {
    return make_float3(v.x + f, v.y + f, v.z + f);
}

extern "C" __global__ void kernel_entry(float force, Body* body, int num_bodies) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed bounds guard
    float3 vel = body[idx].velocity;  // Out-of-bounds read if idx >= num_bodies

    __shared__ float3 shared_velocity[256];
    shared_velocity[threadIdx.x] = vel;
    __syncthreads();

    vel = add_force(shared_velocity[threadIdx.x], force);
    shared_velocity[threadIdx.x] = vel;
    __syncthreads();

    if (threadIdx.x == 0) {
        body[idx].velocity = vel;
    }
}
