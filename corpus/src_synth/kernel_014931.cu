// task: Store particle trajectories in a ring buffer (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: pointer to input particle positions
//         numParticles: number of particles
//         buffer: pointer to shared memory buffer for storing trajectories
// bounds: particles, buffer have sufficient space for trajectories
// launch: grid size: 1, block size: numParticles

extern "C" __global__ void kernel_entry(float* particles, int numParticles, float* buffer) {
    int tid = threadIdx.x;
    
    if (tid < numParticles) {
        // Write particle trajectory to shared memory
        buffer[tid + 1] = particles[tid];  // Out-of-bounds write
        
        // Ensure all writes are visible before reading back
        __syncthreads();
        
        // Read back and write again to simulate processing
        float value = buffer[tid];
        buffer[tid] = value * 2.0f;
    }
}
