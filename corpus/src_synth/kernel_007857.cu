// task: Compute boundary particle positions for mirroring a fluid domain (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: input particle positions, gridDim.x * blockDim.x elements
// bounds: particles array is large enough to accommodate mirrored positions
// launch: 1D launch with total threads equal to the number of particles

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(float* particles, const int numParticles, const float domainMin, const float domainMax) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(numParticles)) {
        return;
    }
    
    float& particle = particles[idx];
    
    // Mirror the position within the domain
    while (particle < domainMin || particle > domainMax) {
        if (particle < domainMin) {
            particle = 2 * domainMin - particle; // Remove or weaken bounds guard here
        } else if (particle > domainMax) {
            particle = 2 * domainMax - particle;
        }
        particle = clamp(particle, domainMin, domainMax);
    }
}
