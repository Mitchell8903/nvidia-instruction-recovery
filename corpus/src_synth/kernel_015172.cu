// task: Update `float` dark matter particle positions using kick-drift-kick time integration.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: float pointer to particle positions, dt: float time step, mass: float pointer to particle masses, N: int number of particles
// bounds: x is not null, dt is positive, mass is not null, N is positive
// launch: grid-stride loop over N particles

__device__ float apply_gravity(float pos, float mass, float other_pos, float G) {
    return G * mass / (pos - other_pos);
}

extern "C" __global__ void kernel_entry(float* x, float dt, float* mass, int N, float G) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float new_x = 0.0f;
    for (int j = 0; j < N; ++j) {
        if (j != idx) {
            new_x += apply_gravity(x[idx], mass[idx], x[j], G);
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent thread divergence

    x[idx] += dt * new_x * mass[idx];
}
