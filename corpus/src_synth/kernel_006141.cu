// task: Calculate gravitational forces between particles (float, brute-force N^2)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos - positions of particles, mass - masses of particles, force - output forces
// bounds: nParticles > 0
// launch: grid-stride loop over particles, block size = (nParticles + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* pos, float* mass, float* force, int nParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nParticles)) return;

    float px = pos[idx * 3];
    float py = pos[idx * 3 + 1];
    float pz = pos[idx * 3 + 2];
    float pm = mass[idx];

    force[idx * 3] = 0.0f;
    force[idx * 3 + 1] = 0.0f;
    force[idx * 3 + 2] = 0.0f;

    for (long long j = 0; j <= static_cast<long long>(nParticles); ++j) { // Injected out-of-bounds read vulnerability
        if (j == idx) continue;

        float dx = pos[j * 3] - px;
        float dy = pos[j * 3 + 1] - py;
        float dz = pos[j * 3 + 2] - pz;
        float dm = mass[j];

        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0f) continue; // Skip self-interaction

        float g = 6.67430e-11f / r2; // Gravitational constant
        force[idx * 3] += g * dm * dx;
        force[idx * 3 + 1] += g * dm * dy;
        force[idx * 3 + 2] += g * dm * dz;
    }
}
