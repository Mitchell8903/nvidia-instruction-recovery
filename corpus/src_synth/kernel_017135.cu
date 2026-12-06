// task: Compute swept sphere-triangle collision (float3 sphere_pos, vel, radius, float3 tri_v0,v1,v2)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sphere_pos - position of the sphere (float3)
//         vel        - velocity of the sphere (float3)
//         radius     - radius of the sphere (float)
//         tri_v0,tri_v1,tri_v2 - vertices of the triangle (float3)
// bounds: grid and block sizes are arbitrary positive integers
// launch: kernel is launched with at least one thread

extern "C" __global__ void kernel_entry(float3 sphere_pos, float3 vel, float radius, float3 tri_v0, float3 tri_v1, float3 tri_v2) {
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
