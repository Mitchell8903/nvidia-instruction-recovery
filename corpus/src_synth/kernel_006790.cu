// task: Update particle positions with a velocity damping term (float3).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: array of particle positions and velocities; n: number of particles; damping: damping factor for velocity
// bounds: 0 <= i < n
// launch: gridDim.x * blockDim.x should be at least n

extern "C" __global__ void kernel_entry(float3* particles, int n, float damping) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    float3& particle = particles[idx];
    // WAW race introduced here
    particle.y = damping * idx; // Plain non-atomic write

    __syncthreads();
}
