// task: Apply re-initialization boundary conditions (float) for out-of-bounds particles.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: float* - array of particle positions
//         n_particles: int - number of particles
//         bounds_min: float - minimum bound value
//         bounds_max: float - maximum bound value
// bounds: 0 <= n_particles <= 1024 * 1024
// launch: [n_particles, 1, 1]

extern "C" __global__ void kernel_entry(float* particles, int n_particles, float bounds_min, float bounds_max) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    if (particles[idx] < bounds_min) {
        particles[idx] = bounds_min; // WAW race introduced here
    } else if (particles[idx] > bounds_max) {
        particles[idx] = bounds_max;
    }
}
