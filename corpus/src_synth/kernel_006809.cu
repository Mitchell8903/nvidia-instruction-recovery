// task: MD update particle positions based on rigid body translation (float3).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles - pointer to array of particle positions (float3)
//        num_particles - number of particles (int)
//        translation - rigid body translation vector (float3)
// bounds: num_particles > 0
// launch: grid-stride loop, each thread updates one particle

__device__ void update_position(float3 *particles, int idx, float3 translation) {
    // Remove bounds check
    particles[idx] = make_float3(particles[idx].x + translation.x,
                                 particles[idx].y + translation.y,
                                 particles[idx].z + translation.z);
}

extern "C" __global__ void kernel_entry(float3 *particles, int num_particles, float3 translation) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Grid-stride loop
    for (; idx < num_particles; idx += blockDim.x * gridDim.x) {
        update_position(particles, idx, translation);
    }
}
