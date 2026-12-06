// task: Update velocities using leapfrog integrator (double)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *velocities, const double *forces, int nParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nParticles)) return;

    velocities[idx] += forces[idx] * 0.5;
}
