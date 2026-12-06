// task: Apply force capping for stability during energy minimization (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_forces: input forces to be capped; n_atoms: number of atoms; max_force: maximum allowed force per atom
// bounds: 0 <= i < n_atoms, -max_force <= d_forces[i] <= max_force
// launch: n_atoms / block_size

__device__ double cap_force(double force, double max_force) {
    if (force > max_force) return max_force;
    if (force < -max_force) return -max_force;
    return force;
}

extern "C" __global__ void kernel_entry(double *d_forces, int n_atoms, double max_force) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;

    // Removed __syncthreads() to introduce WAR data race
    d_forces[i] = cap_force(d_forces[i], max_force);
}
