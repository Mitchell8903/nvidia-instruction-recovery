// task: Calculate the maximum velocity observed in a particle system (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   velocities: pointer to an array of particle velocities
// bounds: velocities points to a valid float array of size at least numParticles
// launch: grid stride loop, block size multiple of warp size

extern "C" __global__ void kernel_entry(const float* velocities, float* max_velocity, int numParticles) {
    extern __shared__ float s_maxVelocity[];

    // Initialize shared memory
    s_maxVelocity[threadIdx.x] = -1.0f;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Grid-stride loop to avoid bank conflicts and maximize occupancy
    while (idx < numParticles) {
        float v = velocities[idx];
        if (v > s_maxVelocity[threadIdx.x]) {
            s_maxVelocity[threadIdx.x] = v;
        }
        idx += blockDim.x * gridDim.x;
    }

    // Reduce within each warp
    for (int i = warpSize / 2; i > 0; i /= 2) {
        if (threadIdx.x < i && threadIdx.x + i < blockDim.x) {
            s_maxVelocity[threadIdx.x] = max(s_maxVelocity[threadIdx.x], s_maxVelocity[threadIdx.x + i]);
        }
        __syncthreads();
    }

    // Write result to shared memory
    if (threadIdx.x == 0) {
        s_maxVelocity[0] = s_maxVelocity[1];
    }
    // Removed __syncthreads()

    // Reduce across blocks
    if (blockIdx.x > 0) {
        max_velocity[blockIdx.x - 1] = max(max_velocity[blockIdx.x - 2], max_velocity[blockIdx.x - 1]);
    }

    // Write final result to global memory
    if (blockIdx.x == gridDim.x - 1 && threadIdx.x == 0) {
        *max_velocity = s_maxVelocity[0];
    }
}
