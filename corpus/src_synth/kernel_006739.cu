// task: Re-scale particle velocities to maintain constant temperature (float3, Gpu-wide).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* velocities, float* inverseMasses, float temperature, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float3 vel = make_float3(velocities[3 * idx], velocities[3 * idx + 1], velocities[3 * idx + 2]);
    float invMass = inverseMasses[idx];

    // Calculate kinetic energy
    float3 momentum = make_float3(vel.x * invMass, vel.y * invMass, vel.z * invMass);
    float kineticEnergy = 0.5f * (momentum.x * momentum.x + momentum.y * momentum.y + momentum.z * momentum.z);

    // Scale velocities to maintain constant temperature
    float scale = sqrt(temperature / (2.0f * kineticEnergy));
    velocities[3 * idx] = vel.x * invMass * scale;  // WAW race here
    velocities[3 * idx + 1] = vel.y * invMass * scale;  // WAW race here
    velocities[3 * idx + 2] = vel.z * invMass * scale;  // WAW race here
}
