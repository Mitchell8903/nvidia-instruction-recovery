// task: Filter and sort particles by cell ID using a counting sort (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: input array of particle positions (int)
//         cell_ids: output array to store sorted particle indices (int)
//         num_particles: number of particles in the input array (int)
// bounds: num_particles > 0, particles and cell_ids have enough space
// launch: gridDim.x * blockDim.x >= num_particles

extern "C" __global__ void kernel_entry(const int* particles, int* cell_ids, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Example particle filtering condition: only consider particles with even IDs
    if ((particles[idx] & 1) == 0) {
        cell_ids[idx] = particles[idx]; // WAW race here, multiple threads could write to the same cell_id index
    } else {
        cell_ids[idx] = -1; // Invalid cell ID for filtered particles
    }
}
