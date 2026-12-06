// task: Compute `float` SPH pressure gradient force with `shared memory` for kernel derivatives.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: pointer to particle data (position, density, etc.)
// bounds: particles are indexed from 0 to N-1
// launch: N particles, any valid grid/block size

__device__ float calculatePressureGradientForce(float rho, float targetRho, float h) {
    return (rho - targetRho) / (h * h);
}

extern "C" __global__ void kernel_entry(const float* particles, float* forces, int N, float h, float targetRho) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float forceX = 0.0f, forceY = 0.0f, forceZ = 0.0f;

    __shared__ float sharedParticles[256][4]; // Assuming max threads per block is 256
    int sharedIdx = threadIdx.x;
    if (idx < N) {
        sharedParticles[sharedIdx][0] = particles[idx * 4 + 0];
        sharedParticles[sharedIdx][1] = particles[idx * 4 + 1];
        sharedParticles[sharedIdx][2] = particles[idx * 4 + 2];
        sharedParticles[sharedIdx][3] = particles[idx * 4 + 3];
    }
    __syncthreads();

    for (int i = 0; i < blockDim.x; ++i) {
        int neighborIdx = idx - i;
        if (neighborIdx < 0) continue;

        float dx = sharedParticles[sharedIdx][0] - sharedParticles[i][0];
        float dy = sharedParticles[sharedIdx][1] - sharedParticles[i][1];
        float dz = sharedParticles[sharedIdx][2] - sharedParticles[i][2];

        float distSquared = dx * dx + dy * dy + dz * dz;
        if (distSquared < h * h) {
            float distance = sqrtf(distSquared);
            float pressureGradientForce = calculatePressureGradientForce(sharedParticles[neighborIdx][3], targetRho, h) / distance;

            forceX += pressureGradientForce * dx;
            forceY += pressureGradientForce * dy;
            forceZ += pressureGradientForce * dz;
        }
    }

    // Introduce out-of-bounds write
    forces[idx * 4 + 4] = forceX; // Writing to idx*4+4 instead of idx*4+3

}
