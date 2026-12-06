// task: Compute long-range Coulombic correction (double precision).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   q1: charge of first particle, q2: charge of second particle, r: distance between particles
// bounds: q1 and q2 are non-zero, r > 0
// launch: grid-stride loop over (q1, q2, r) triplets

extern "C" __global__ void kernel_entry(double* result, double q1, double q2, double r) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 1) {
        return;
    }
    
    if (threadIdx.x % 2 == 0) { // divergent thread
        __syncthreads();
    }
    
    double coulombic_correction = (q1 * q2 / r);
    atomicAdd(result, coulombic_correction);
}
