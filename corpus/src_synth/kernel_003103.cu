// task: Store photons in a K-D tree (float, atomic).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   photons: float array of photon positions (x, y, z)
// bounds: photons is at least gridDim.x * blockDim.x elements
// launch: must be called with gridDim.x = number of points / blockDim.x

extern "C" __global__ void kernel_entry(float* photons) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x - 1) return;

    // Example operation: set each photon position to zero
    photons[idx + 1] = 0.0f; // OOB write here
}
