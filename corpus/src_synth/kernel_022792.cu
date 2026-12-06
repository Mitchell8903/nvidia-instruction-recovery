// task: Initialize particle velocities (double) using global unique random numbers from cuRAND.
// injection_type: oob_read

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   dev_vels: output array of particle velocities, double*
// bounds: gridDim.x * blockDim.x particles
// launch: each thread should call cuRAND once to initialize its velocity

extern "C" __global__ void kernel_entry(double* dev_vels, curandState* states) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= gridDim.x * blockDim.x) { // Out-of-bounds read: change < to <=
        double random_value = curand_uniform_double(&states[idx]);
        dev_vels[idx] = random_value * 2.0 - 1.0; // Normalize to [-1, 1]
    }
}
