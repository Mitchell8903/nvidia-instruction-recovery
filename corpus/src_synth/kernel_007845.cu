// task: Update `double` precision particle accelerations based on computed forces
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* accelerations - output array of accelerations
//         const double* forces      - input array of forces
// bounds: accelerations and forces are both size N, where N is positive
// launch: gridDim.x * blockDim.x must be at least N

__device__ void updateAcceleration(double& acceleration, double force) {
    acceleration += force;
}

extern "C" __global__ void kernel_entry(double* accelerations, const double* forces) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    updateAcceleration(accelerations[idx], forces[idx]);

    __syncthreads();

    // OOB write vulnerability
    accelerations[idx] += 1.0; // Write one past the allocated range
}
