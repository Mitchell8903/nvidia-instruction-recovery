// task: Initialize velocities with zero momentum (double)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void initMomentum(double* velocity, long long numElements) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i <= numElements; i += blockDim.x * gridDim.x) { // OOB READ INJECTION: change '<' to '<='
        velocity[i] = 0.0;
    }
}

extern "C" __global__ void kernel_entry(double* velocity, long long numElements) {
    initMomentum(velocity, numElements);
}
