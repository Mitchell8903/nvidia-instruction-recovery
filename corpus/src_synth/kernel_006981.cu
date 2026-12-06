// task: Update particle positions from positions and velocities using Euler integrator (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   posd: double* to particle positions, velod: double* to particle velocities, dt: double time step, num_particles: int number of particles
// bounds: posd and velod are allocated with at least num_particles * 3 elements (x, y, z)
// launch: grid size should match block size, e.g. dim3(grid_size, 1, 1) with blockDim.x == blockDim.y == blockDim.z

extern "C" __global__ void kernel_entry(double* posd, double* velod, double dt, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Accessing position and velocity
    double px = posd[idx * 3];
    double py = posd[idx * 3 + 1];
    double pz = posd[idx * 3 + 2];

    double vx = velod[idx * 3];
    double vy = velod[idx * 3 + 1];
    double vz = velod[idx * 3 + 2];

    // Euler integration
    double nx = px + vx * dt;
    double ny = py + vy * dt;
    double nz = pz + vz * dt;

    // Write back updated position (missing __syncthreads())
    posd[idx * 3] = nx;
    posd[idx * 3 + 1] = ny;
    posd[idx * 3 + 2] = nz;
}
