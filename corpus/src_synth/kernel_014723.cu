// task: Generate uniform float numbers (PCG32) into an array of structs for particle data.
// injection_type: safe

#include <cuda_runtime.h>

struct Particle {
    float position[3];
    float velocity;
};

// args:   count - number of particles, seed - initial random seed
// bounds: count > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(int count, unsigned long long seed, Particle* particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    unsigned long long state = seed + idx;
    for (int i = 0; i < 32; ++i) {
        state *= 6364136223852987983ULL;
        state += 1442695040888963407ULL;
    }
    float random = (state >> 32) * (1.0f / 4294967296.0f);

    particles[idx].position[0] = random * 100.0f - 50.0f;
    particles[idx].position[1] = random * 100.0f - 50.0f;
    particles[idx].position[2] = random * 100.0f - 50.0f;
    particles[idx].velocity = random * 10.0f - 5.0f;
}
