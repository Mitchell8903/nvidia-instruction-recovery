// task: SPH pressure calculation for compressible flow (float, ideal gas EOS).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *pressure, float *density, const float gamma, const float k, int numParticles
// bounds: none, assumes valid pointers and positive grid/block sizes
// launch: numParticles must be divisible by blockDim.x

extern "C" __global__ void kernel_entry(float *pressure, float *density, const float gamma, const float k, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float d_i = density[idx];
    float p_i = pressure[idx];

    // Ideal gas EOS: p_i = (gamma - 1) * k * d_i^gamma
    if (d_i > 0.0f && gamma > 1.0f && k >= 0.0f) {
        pressure[idx] = 2.0f * ((gamma - 1.0f) * k * powf(d_i, gamma)); // WAW data race here
    } else {
        pressure[idx] = 0.0f; // Handle invalid inputs or set to zero
    }
}
