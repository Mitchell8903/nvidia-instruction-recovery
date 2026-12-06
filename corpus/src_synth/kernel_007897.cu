// task: Update `float` particle positions using a warp-level average velocity
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: float* - Array of particle positions (3 floats per particle)
// bounds: particles is aligned to 128 bytes, grid and block sizes are powers of 2
// launch: gridDim.x * blockDim.x must be divisible by the number of particles
extern "C" __global__ void kernel_entry(float* particles) {
    const int stride = blockDim.x * gridDim.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure we don't access out-of-bounds memory
    if (idx >= stride / 3) return; // Each particle has 3 floats, so divide by 3

    __shared__ float sharedParticles[128];

    // Load particles into shared memory with bounds check
    int sharedIdx = threadIdx.x % 4;
    if (threadIdx.x < stride / 3 && idx + sharedIdx * 3 <= stride) { // oob_read vulnerability here
        sharedParticles[threadIdx.x] = particles[idx + sharedIdx * 3];
    }
    __syncthreads();

    // Warp-level average
    float avgX = 0.0f, avgY = 0.0f, avgZ = 0.0f;
    for (int offset = 1; offset < warpSize; offset *= 2) {
        avgX += __shfl_xor_sync(0xffffffff, sharedParticles[threadIdx.x], offset);
        avgY += __shfl_xor_sync(0xffffffff, sharedParticles[threadIdx.x + blockDim.x / 4], offset);
        avgZ += __shfl_xor_sync(0xffffffff, sharedParticles[threadIdx.x + 2 * blockDim.x / 4], offset);
    }
    if (threadIdx.x < blockDim.x / 4) {
        avgX /= warpSize;
        avgY /= warpSize;
        avgZ /= warpSize;
    }

    // Store the average back to global memory
    if (threadIdx.x == 0 && idx + sharedIdx * 3 < stride) {
        particles[idx + sharedIdx * 3] = avgX;
        particles[idx + sharedIdx * 3 + 1] = avgY;
        particles[idx + sharedIdx * 3 + 2] = avgZ;
    }
}
