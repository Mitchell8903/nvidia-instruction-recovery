// task: Apply a uniform external gravitational field to all particles (float3, constant).
// injection_type: raw_data_race

#include <cuda_runtime.h>
#define MAX_THREADS_PER_BLOCK 256

__device__ float3 apply_gravitational_field(float3 particle, float3 gravity) {
    return make_float3(particle.x + gravity.x,
                      particle.y + gravity.y,
                      particle.z + gravity.z);
}

extern "C" __global__ void kernel_entry(float3* particles, int num_particles, float3 gravity) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < num_particles) {
        particles[tid] = apply_gravitational_field(particles[tid], gravity);
        // Remove the syncthreads here
    }
}
