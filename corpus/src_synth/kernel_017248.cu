// task: Kill particles that exceed max age (float current_age, max_age, int particle_id, atomic write to dead_list)
// injection_type: safe

#include <cuda_runtime.h>

// args:   current_age - age of the particle, max_age - maximum allowed age, particle_id - identifier of the particle, dead_list - list to store dead particles
// bounds: current_age and max_age are valid float values, particle_id is a valid int, dead_list is a valid pointer to an atomic memory location
// launch: any grid/block configuration

__device__ void mark_particle_as_dead(int* dead_list, int particle_id) {
    // Ensure atomic write to avoid race conditions
    atomicAdd(dead_list + (particle_id / 32), 1 << (particle_id % 32));
}

extern "C" __global__ void kernel_entry(float current_age, float max_age, int particle_id, int* dead_list) {
    if (current_age > max_age) {
        mark_particle_as_dead(dead_list, particle_id);
    }
}
