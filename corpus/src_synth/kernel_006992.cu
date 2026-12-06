// task: Copy particle positions from global to shared memory for block-level processing (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* g_particles, float* s_particles, int numParticles) {
    // args:   g_particles - pointer to global particle positions array
    //         s_particles - pointer to shared particle positions array
    //         numParticles - number of particles
    // bounds: numParticles is positive and less than or equal to blockDim.x * gridDim.x
    // launch: 1D block with size numParticles

    int tid = threadIdx.x;
    if (tid <= numParticles) {  // Out-of-bounds write introduced here
        s_particles[tid] = g_particles[tid];
    }
}
