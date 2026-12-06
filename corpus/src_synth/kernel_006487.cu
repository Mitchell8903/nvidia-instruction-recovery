// task: SPH pressure calculation with Tait equation of state (float, per particle).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: Pointer to particle data
//         nParticles: Number of particles
//         h: Particle spacing
// launch: Min(32, blockDim.x), 1, gridDim.x

__device__ float taitEquation(float rho, float rho0, float B, float K) {
    return B * (K / (pow(rho / rho0, 7.0f) - 1.0f) + 1.0f);
}

extern "C" __global__ void kernel_entry(float* particles, int nParticles, float h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    float rho = particles[idx];
    float rho0 = 1.0f; // Reference density
    float B = 50000.0f; // Bulk modulus
    float K = 2000000.0f; // Constant in Tait equation

    float pressure = taitEquation(rho, rho0, B, K);
    // Removed __syncthreads() to introduce WAR data race
    particles[idx] = pressure;
}
