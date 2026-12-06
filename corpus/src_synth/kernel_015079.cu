// task: Update particle positions using adaptive step size control (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float update_position(float* particles, int idx, float dt) {
    // Example update rule: move particle in x-direction by dt
    particles[idx * 3] += dt;
    return particles[idx * 3];
}

extern "C" __global__ void kernel_entry(float* particles, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= gridDim.x * blockDim.x) { // Out-of-bounds write vulnerability
        update_position(particles, idx, dt);
    }
}
