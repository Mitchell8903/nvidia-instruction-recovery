// task: Compute particle density for particles with `double` precision mass and `float` positions
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   masses: Pointer to double precision masses of particles
// bounds: N is total number of particles, grid size must be at least (N+2) x 1 for boundary conditions
// launch: Grid dimensions (grid.x = N + 2), Block dimensions (block.x = min(N, max_threads_per_block))
extern "C" __global__ void kernel_entry(const double* masses, float* densities, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Apply boundary conditions
    const int i = idx + 1;

    float density = 0.0f;
    for (int j = -1; j <= 1; ++j) {
        int neighborIdx = i + j;
        if (neighborIdx < 0 || neighborIdx >= N) continue;

        density += static_cast<float>(masses[neighborIdx]);
    }

    // Remove __syncthreads() to introduce WAR race
    // densities[idx] = density; // Uncommenting this line would make it a read-after-write instead

    // Swap the order of read and write to expose WAR race
    densities[idx] = density;
}
