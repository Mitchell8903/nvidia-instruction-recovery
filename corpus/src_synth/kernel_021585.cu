// task: Store float particle history to texture memory for replay/visualization
// injection_type: oob_write

#include <cuda_runtime.h>

#define PARTICLE_SIZE 4 // Number of floats per particle (e.g., x, y, z, velocity)

__device__ void store_particle_history(float* __restrict__ history, float* __restrict__ particles, int particle_id, int history_index) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < PARTICLE_SIZE) {
        // Injected out-of-bounds write: change '<' to '<='
        history[history_index * PARTICLE_SIZE + idx] = particles[particle_id * PARTICLE_SIZE + idx];
    }
}

extern "C" __global__ void kernel_entry(float* history, float* particles, int num_particles, int max_history_length, int particle_id) {
    if (particle_id >= num_particles) return;

    int history_index = threadIdx.x + blockIdx.x * blockDim.x;
    if (history_index < max_history_length) {
        store_particle_history(history, particles, particle_id, history_index);
    }
}
