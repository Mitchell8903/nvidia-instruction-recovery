// task: Detect AABB collisions between particles (float3 positions).
// injection_type: divergent_thread

#include <cuda_runtime.h>

struct Particle {
    float3 pos;
};

extern "C" __global__ void kernel_entry(Particle* particles, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    for (int j = idx + 1; j < numParticles; ++j) {
        float3 p1 = particles[idx].pos;
        float3 p2 = particles[j].pos;

        // AABB collision detection
        bool collide = true;
        for (int k = 0; k < 3; ++k) {
            if (p1.x + p1.y * 1e-6f < p2.x - p2.y * 1e-6f || 
                p1.x - p1.y * 1e-6f > p2.x + p2.y * 1e-6f ||
                p1.z + p1.y * 1e-6f < p2.z - p2.y * 1e-6f ||
                p1.z - p1.y * 1e-6f > p2.z + p2.y * 1e-6f) {
                collide = false;
                break;
            }
        }

        if (collide) {
            // Handle collision
        }
    }

    __syncthreads();  // Divergent barrier: only some threads reach here
}
