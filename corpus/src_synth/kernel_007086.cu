// task: Perform a multi-block reduction of kinetic energy using cooperative groups (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* positions, double* velocities, double* masses, double* kinetic_energies, int num_particles) {
    // args:   positions: [in]  particle positions (x,y,z)
    //         velocities: [in] particle velocities (vx,vy,vz)
    //         masses:     [in] particle masses
    //         kinetic_energies: [out] kinetic energy of each particle
    //         num_particles:    [in] total number of particles
    // bounds: num_particles > 0
    // launch: gridDim.x * blockDim.x >= num_particles

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        double px = positions[idx * 3];
        double py = positions[idx * 3 + 1];
        double pz = positions[idx * 3 + 2];
        double vx = velocities[idx * 3];
        double vy = velocities[idx * 3 + 1];
        double vz = velocities[idx * 3 + 2];
        kinetic_energies[idx] = 0.5 * masses[idx] * (vx * vx + vy * vy + vz * vz);
    }
}
