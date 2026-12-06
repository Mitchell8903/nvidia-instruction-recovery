// task: Update accelerations from forces (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float updateAcceleration(float force) {
    // Example: assume constant mass for simplicity
    const float mass = 1.0f;
    return force / mass;
}

extern "C" __global__ void kernel_entry(float* force, float* acceleration, int numParticles) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid <= static_cast<long long>(numParticles)) { // Change to out-of-bounds
        acceleration[tid] = updateAcceleration(force[tid]); // Change to out-of-bounds
    }
}
