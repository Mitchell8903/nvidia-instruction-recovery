// task: Initialize particle velocities (double) using random numbers generated per warp.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   velocities: double pointer to store particle velocities [out]
// bounds: gridDim.x * blockDim.x must be less than or equal to the total number of particles
// launch: one block per particle

__device__ double random_double() {
    return __double2float_rn(((unsigned long long)blockIdx.x * blockIdx.y * threadIdx.z + (unsigned long long)threadIdx.x * threadIdx.y + threadIdx.z) * 134775813);
}

extern "C" __global__ void kernel_entry(double* velocities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        double random_val = random_double();
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        velocities[idx] = random_val - 0.5;
    }
}
