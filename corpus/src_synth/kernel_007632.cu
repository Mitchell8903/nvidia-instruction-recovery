// task: Filter out-of-bounds particles during grid generation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* particles - input array of particle positions
// bounds: particles points to a valid array of size n * 3 where n is the number of particles
// launch: grid and block sizes must be such that each thread processes at least one particle

__device__ __forceinline__ bool inBounds(float x, float y, float z) {
    return (x >= -1.0f && x <= 1.0f) && (y >= -1.0f && y <= 1.0f) && (z >= -1.0f && z <= 1.0f);
}

extern "C" __global__ void kernel_entry(float* particles, char* validParticles, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = particles[idx * 3];
        float y = particles[idx * 3 + 1];
        float z = particles[idx * 3 + 2];

        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        validParticles[idx] = inBounds(x, y, z);
    }
}
