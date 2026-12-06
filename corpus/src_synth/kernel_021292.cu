// task: Evaluate float Sphere function fitness for each particle
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: array of particle positions (float3), count: number of particles (int)
// bounds: particles array is at least count elements long, no negative coordinates
// launch: grid size must be 1x1, block size must be count or more

extern "C" __global__ void kernel_entry(float3* particles, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float x = particles[idx].x;
    float y = particles[idx].y;
    float z = particles[idx].z;

    // Sphere function: f(x,y,z) = x^2 + y^2 + z^2
    float fitness = x * x + y * y + z * z;

    // Store the fitness value back to global memory (if needed)
    // particles[idx] = make_float3(fitness, 0.0f, 0.0f);
}
