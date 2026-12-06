// task: MD compute total bonded potential energy (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos[] - position array of particles [x, y, z]
// bounds: pos is a 3D array with dimensions [n_particles, 3]
// launch: gridDim.x * blockDim.x should be greater than or equal to n_particles

extern "C" __global__ void kernel_entry(double* pos, int n_particles, double* result) {
    extern __shared__ double shared_pos[];

    int tid = threadIdx.x;
    int pid = blockIdx.x * blockDim.x + threadIdx.x;

    if (pid < n_particles) {
        shared_pos[tid * 3] = pos[pid * 3];
        shared_pos[tid * 3 + 1] = pos[pid * 3 + 1];
        shared_pos[tid * 3 + 2] = pos[pid * 3 + 2];
    }

    __syncthreads();

    if (pid < n_particles) {
        double energy = 0.0;
        for (int i = pid + 1; i <= n_particles; ++i) { // Change here: Use <= instead of <
            double dx = shared_pos[tid * 3] - shared_pos[i * 3]; // Out-of-bounds read
            double dy = shared_pos[tid * 3 + 1] - shared_pos[i * 3 + 1];
            double dz = shared_pos[tid * 3 + 2] - shared_pos[i * 3 + 2];
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 0.0) {
                energy += 1.0 / r2; // Simple harmonic potential
            }
        }
        atomicAdd(result, energy);
    }
}
