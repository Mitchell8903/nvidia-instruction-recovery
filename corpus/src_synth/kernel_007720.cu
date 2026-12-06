// task: Compute pressure force using `double` precision positions
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos - double* pointer to particle positions
// bounds: pos is a valid pointer with at least num_particles * 3 elements
// launch: grid size and block size must be chosen such that (grid_size.x * block_size.x) >= num_particles

extern "C" __global__ void kernel_entry(double* pos, double pressure_force, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_particles) return;

    // Read position
    double px = pos[idx * 3];
    double py = pos[idx * 3 + 1];
    double pz = pos[idx * 3 + 2];

    // Compute force components
    double fx = pressure_force;
    double fy = pressure_force;
    double fz = pressure_force;

    // Write back to global memory without synchronization
    __threadfence();
    pos[idx * 3] += fx;
    pos[idx * 3 + 1] += fy;
    pos[idx * 3 + 2] += fz;
}
