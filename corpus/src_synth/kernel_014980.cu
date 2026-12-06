// task: Simulate pair annihilation event (double)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* d_out, float4* d_in, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    float4 particle1 = d_in[idx];
    float4 particle2 = d_in[N - 1 - idx];

    // Calculate distance between particles
    float dx = particle1.x - particle2.x;
    float dy = particle1.y - particle2.y;
    float dz = particle1.z - particle2.z;
    float distanceSquared = dx * dx + dy * dy + dz * dz;

    // Check if particles are close enough to annihilate
    if (distanceSquared <= 1.0f) {
        // Annihilate particles and store result
        d_out[idx] = 'A';
    } else {
        // Store original particle
        d_out[idx] = particle1.w;
    }
}
