// task: Compute `double` position update for `struct Particle` based on velocity and `float` time delta
// injection_type: waw_data_race

#include <cuda_runtime.h>

typedef struct {
    double x;
    double y;
    double z;
} Vec3d;

typedef struct {
    Vec3d position;
    Vec3d velocity;
} Particle;

extern "C" __global__ void kernel_entry(Particle *particles, float dt, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        particles[idx].position.x += particles[idx].velocity.x * dt; // WAW race here
        particles[idx].position.y += particles[idx].velocity.y * dt; // WAW race here
        particles[idx].position.z += particles[idx].velocity.z * dt; // WAW race here
    }
}
