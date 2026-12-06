// task: Evaluate sphere function fitness (float) for all particles.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* particles - input array of particle positions (x, y, z)
// bounds: particles is at least 3 elements in size
// launch: gridDim.x * blockDim.x should be at least the number of particles
extern "C" __global__ void kernel_entry(float* particles) {
    const int particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIndex >= 3) return; // Bounds check

    float x = particles[particleIndex];
    float y = particles[particleIndex + 1];
    float z = particles[particleIndex + 2];

    float fitness = x * x + y * y + z * z;

    __syncthreads();

    particles[particleIndex] += 1.0f; // Out-of-bounds write
}
