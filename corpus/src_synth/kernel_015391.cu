// task: Compute `double` barycenter position for a particle system.
// injection_type: war_data_race

// args:   positions: double pointer to particle positions, masses: double pointer to particle masses, num_particles: int number of particles, barycenter_pos: double pointer to output barycenter position
// bounds: positions and masses are non-null pointers; 0 <= num_particles < INT_MAX
// launch: grid-stride loop over particles; synchronize after read/write shared memory

#include <cuda_runtime.h>

__device__ void calc_barycenter(double *positions, double *masses, int num_particles, double *barycenter_pos) {
    extern __shared__ double s_positions[];
    extern __shared__ double s_masses[];

    int tid = threadIdx.x;
    int pid = blockIdx.x * blockDim.x + threadIdx.x;

    if (pid < num_particles) {
        s_positions[tid] = positions[pid];
        s_masses[tid] = masses[pid];
    } else {
        s_positions[tid] = 0.0;
        s_masses[tid] = 0.0;
    }

    // Removed __syncthreads() here
    double sum_pos = 0.0;
    double sum_mass = 0.0;

    for (int i = 0; i < blockDim.x; ++i) {
        sum_pos += s_positions[i];
        sum_mass += s_masses[i];
    }

    // Replaced __syncthreads() with another __syncthreads()
    if (tid == 0) {
        barycenter_pos[blockIdx.x] = sum_pos / sum_mass;
    }
}

extern "C" __global__ void kernel_entry(double *positions, double *masses, int num_particles, double *barycenter_pos) {
    calc_barycenter(positions, masses, num_particles, barycenter_pos);
}
