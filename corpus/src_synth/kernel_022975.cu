// task: Calculate new particle velocities (float) for a chaotic PSO variant.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p: particle positions, v: particle velocities, g: global best position, r1: random number 1, r2: random number 2, w: inertia weight, c1: cognitive factor, c2: social factor
// bounds: nParticles is the number of particles; each position and velocity vector has dim dimensions; positions and velocities are initialized to zero
// launch: grid stride loop over all particles

extern "C" __global__ void kernel_entry(float *p, float *v, const float *g, const float *r1, const float *r2, float w, float c1, float c2, int nParticles, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    for (int d = 0; d < dim; ++d) {
        v[idx * dim + d] = w * v[idx * dim + d] +
                           c1 * r1[idx * dim + d] * (g[d] - p[idx * dim + d]) +
                           c2 * r2[idx * dim + d] * (g[d] - p[idx * dim + d]);
    }
}
