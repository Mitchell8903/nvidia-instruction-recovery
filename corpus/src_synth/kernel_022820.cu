// task: Calculate new particle velocities (double) with a time-varying acceleration coefficients.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos - double* pointer to particle positions
//         vel - double* pointer to particle velocities
//         acc - double* pointer to particle accelerations
// bounds: pos, vel, acc arrays have the same length nParticles
// launch: grid size (nParticles + 255) / 256, block size 256

__device__ void update_velocity(double *pos, double *vel, double *acc, int i, int nParticles) {
    if (i >= nParticles) return;
    vel[i] += acc[i]; // OOB read here
}

extern "C" __global__ void kernel_entry(double *pos, double *vel, double *acc, int nParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    update_velocity(pos, vel, acc, idx, nParticles);
}
