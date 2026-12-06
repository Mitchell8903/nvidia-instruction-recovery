// task: Update particle positions (double) and apply a repulsion force from gBest.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: device pointer to double array of particle positions
//         gBest:     device pointer to single gBest position
//         N:         number of particles (int)
// bounds: N > 0, particles and gBest are allocated with at least N elements
// launch: 1D grid of blocks, each block processes a subset of particles

extern "C" __global__ void kernel_entry(double* particles, const double* gBest, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    __shared__ double shared_gBest[3]; // assuming 3D positions
    if (threadIdx.x == 0) {
        shared_gBest[0] = gBest[0];
        shared_gBest[1] = gBest[1];
        shared_gBest[2] = gBest[2];
    }
    __syncthreads();

    double dx = particles[idx * 3 + 0] - shared_gBest[0];
    double dy = particles[idx * 3 + 1] - shared_gBest[1];
    double dz = particles[idx * 3 + 2] - shared_gBest[2];

    double dist = sqrt(dx * dx + dy * dy + dz * dz);
    if (dist < 0.001) dist = 0.001; // avoid division by zero

    double force = 1.0 / dist;
    particles[idx * 3 + 0] += dx * force;
    particles[idx * 3 + 1] += dy * force;
    particles[idx * 3 + 2] += dz * force;

    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // divergent barrier
    }
}
