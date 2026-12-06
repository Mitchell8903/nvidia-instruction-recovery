// task: Perform steepest descent energy minimization step (double precision).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_energy: double pointer to store the computed energy
// bounds: gridDim.x * blockDim.x threads; assumes a 1D grid
// launch: 1 block with number of threads equal to the number of atoms

__device__ double steepest_descent_step(double* forces, double mass, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double force = forces[idx];
    return -force * mass * dt / 2.0;
}

extern "C" __global__ void kernel_entry(double* d_energy, double* forces, double mass, double dt) {
    double energy = steepest_descent_step(forces, mass, dt);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) {  // Injected out-of-bounds write
        atomicAdd(d_energy, energy);      // Writing one past the allocated range
    }
}
