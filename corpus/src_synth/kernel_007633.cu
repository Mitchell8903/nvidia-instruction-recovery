// task: Compute neighbor list with maximum K neighbors per particle (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: input array of particles, nParticles: number of particles, K: maximum neighbors per particle
// bounds: 0 <= particles[i].x < width, 0 <= particles[i].y < height, 0 <= particles[i].z < depth
// launch: blockDim.x = 256, gridDim.x = (nParticles + blockDim.x - 1) / blockDim.x

struct Particle {
    int x;
    int y;
    int z;
};

extern "C" __global__ void kernel_entry(Particle* particles, int nParticles, int K, int width, int height, int depth, int* neighborList, int* counts) {
    int particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIndex >= nParticles) return;

    Particle& particle = particles[particleIndex];
    counts[particleIndex] = 0; // WAW race here

    for (int i = 0; i < nParticles; ++i) {
        if (i == particleIndex) continue;
        Particle& otherParticle = particles[i];

        int dx = abs(otherParticle.x - particle.x);
        int dy = abs(otherParticle.y - particle.y);
        int dz = abs(otherParticle.z - particle.z);

        if (dx < width && dy < height && dz < depth && counts[particleIndex] < K) {
            neighborList[particleIndex * K + counts[particleIndex]] = i;
            ++counts[particleIndex]; // WAW race here
        }
    }
}
