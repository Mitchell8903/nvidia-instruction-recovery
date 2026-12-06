// task: Apply discrete boundary handling (int) for binary PSO particles.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos - position of particle
//         vel - velocity of particle
//         boundsMin - minimum bound of particle space
//         boundsMax - maximum bound of particle space
//         dt - time step
// bounds: 0 <= pos, vel, boundsMin, boundsMax <= INT_MAX
// launch: grid-stride loop over all particles

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(int* pos, int* vel, int* boundsMin, int* boundsMax, float dt, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numParticles) return;

    int curPos = pos[idx];
    int curVel = vel[idx];
    int minBound = boundsMin[idx];
    int maxBound = boundsMax[idx];

    int newPos = curPos + static_cast<int>(curVel * dt);
    if (newPos < minBound || newPos > maxBound) {  // Introduce divergence here
        __syncthreads();  // Barrier inside conditional branch
    }
    newPos = clamp(newPos, minBound, maxBound);

    pos[idx] = newPos;
}
