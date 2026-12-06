// task: Compute viscosity force using shared memory for neighbor particle data (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* particles - pointer to particle data, each particle is a 3D vector (x, y, z)
// bounds: Each dimension of the grid is at least 1 and no more than 256
// launch: Grid stride loop, 1 block per dimension

extern "C" __global__ void kernel_entry(float* particles, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float x = particles[idx * 3];
    float y = particles[idx * 3 + 1];
    float z = particles[idx * 3 + 2];

    // Compute viscosity force for the particle
    // Assume shared memory is used to store neighbor data
    __shared__ float sharedData[16 * 3]; // Adjust size as needed

    int neighborIdx = blockIdx.y * blockDim.x + threadIdx.y;
    if (neighborIdx < numParticles) {
        sharedData[threadIdx.y * 3] = particles[neighborIdx * 3];
        sharedData[threadIdx.y * 3 + 1] = particles[neighborIdx * 3 + 1];
        sharedData[threadIdx.y * 3 + 2] = particles[neighborIdx * 3 + 2];
    }
    
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    // Compute force based on neighbor data
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for (int i = 0; i < blockDim.y; ++i) {
        float dx = x - sharedData[i * 3];
        float dy = y - sharedData[i * 3 + 1];
        float dz = z - sharedData[i * 3 + 2];
        // Assume a simple force calculation (e.g., inverse distance squared)
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        if (dist > 0.0f) {
            fx += dx / dist;
            fy += dy / dist;
            fz += dz / dist;
        }
    }

    // Write result back to global memory
    particles[idx * 3] = fx;
    particles[idx * 3 + 1] = fy;
    particles[idx * 3 + 2] = fz;
}
