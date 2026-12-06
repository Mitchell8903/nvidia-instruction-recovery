// task: Ranked-based ant system pheromone update (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos - global index of the current particle in [0, num_particles)
// bounds: pos is always within valid particle indices.
// launch: grid stride loop with equal number of threads per block.

extern "C" __global__ void kernel_entry(double* pheromones, const double* distances, int num_particles, double alpha) {
    const long long pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= num_particles) return;

    double new_pheromone = 0.0;
    for (int i = 0; i < num_particles; ++i) {
        if (i != pos) {
            new_pheromone += pow(distances[pos * num_particles + i], -alpha);
        }
    }

    pheromones[pos] = new_pheromone;
}
