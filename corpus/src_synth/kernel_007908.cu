// task: Update `float` particle positions using a `__shfl_sync` for average velocity per warp
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles - pointer to an array of particle positions, velocities, and masses
// bounds: particles is a valid pointer; number of particles is a multiple of warp size
// launch: gridDim.x * blockDim.x >= number of particles

__device__ float computeAverageVelocity(float* velocities, int numParticles) {
    float avgVelocity = 0.0f;
    for (int i = threadIdx.x; i < numParticles; i += blockDim.x) {
        avgVelocity += velocities[i];
    }
    avgVelocity /= static_cast<float>(numParticles);
    return __shfl_sync(0xFFFFFFFF, avgVelocity, 0, warpSize);
}

extern "C" __global__ void kernel_entry(float* particles, int numParticles) {
    extern __shared__ float sharedVelocities[];

    int particleIndex = threadIdx.x + blockIdx.x * blockDim.x;
    if (particleIndex <= numParticles) { // out-of-bounds write vulnerability
        float velocity = particles[particleIndex];
        sharedVelocities[threadIdx.x] = velocity;
        __syncthreads();

        float avgVelocity = computeAverageVelocity(sharedVelocities, blockDim.x);
        particles[particleIndex + 1] += avgVelocity; // out-of-bounds write vulnerability
    }
}
