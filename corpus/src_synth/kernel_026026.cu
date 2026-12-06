// task: Generate proposal for HMC using leapfrog integration step (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   q[] - positions, p[] - momenta, m[] - masses, dt - time step, n - number of particles
// bounds: q and p must have at least n elements, m must have at least 1 element if used
// launch: grid stride loop over particles, block size = 128

__device__ double leapfrog(double* q, double* p, double* m, double dt, int idx) {
    // Leapfrog step for HMC
    p[idx] += 0.5 * dt / m[idx];
    q[idx] += dt * p[idx]; // Out-of-bounds write here
    p[idx] -= 0.5 * dt / m[idx];
    return p[idx];
}

extern "C" __global__ void kernel_entry(double* q, double* p, double* m, double dt, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        leapfrog(q, p, m, dt, idx);
    }
}
