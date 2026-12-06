// task: Apply reflective boundary conditions (float) to both positions and velocities simultaneously.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos : float* - positions of particles
//         vel : float* - velocities of particles
//         bounds : float2* - minimum and maximum bounds for each dimension
//         nParticles : int - number of particles
// bounds: 0 <= bounds[i].x < bounds[i].y for all i
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* pos, float* vel, float2* bounds, int nParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nParticles) {
        for (int d = 0; d < 3; ++d) {
            if (pos[idx * 3 + d] < bounds[d].x) {
                pos[idx * 3 + d] = 2.0f * bounds[d].x - pos[idx * 3 + d];
                vel[idx * 3 + d] = -vel[idx * 3 + d];
            } else if (pos[idx * 3 + d] > bounds[d].y) {
                pos[idx * 3 + d] = 2.0f * bounds[d].y - pos[idx * 3 + d];
                vel[idx * 3 + d] = -vel[idx * 3 + d];
            }
        }
        __syncthreads(); // Injected barrier divergence
    }
}
