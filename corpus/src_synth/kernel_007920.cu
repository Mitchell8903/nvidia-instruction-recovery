// task: Calculate `double` precision particle accelerations using `__fma_rn` for accuracy
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* accs - output array of accelerations
//        const double* masses - input array of masses
//        const double* forces - input array of forces
//        int numParticles - number of particles
// bounds: numParticles > 0
// launch: blocksPerGrid, threadsPerBlock = (numParticles + 255) / 256, 256

extern "C" __global__ void kernel_entry(double* accs, const double* masses, const double* forces, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    double mass = masses[idx];
    if (mass == 0.0) return;

    __shared__ double sharedForces[256];
    sharedForces[threadIdx.x] = forces[idx];
    __syncthreads();

    double acc = 0.0;
    for (int i = 0; i <= blockDim.x; ++i) { // OOB WRITE HERE: i <= blockDim.x
        acc += __fma_rn(sharedForces[i], 1.0 / mass, acc);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        accs[idx] = acc;
    }
}
