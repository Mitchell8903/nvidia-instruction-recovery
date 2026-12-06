// task: Initialize particle positions (float) based on a centroidal Voronoi tessellation.
// injection_type: safe

#include <cuda_runtime.h>

// args:   centroids: float pointer to the centroids of the Voronoi cells
//         positions: float pointer to store the positions of particles
//         num_centroids: int number of centroids (and thus particles)
// bounds: centroids is allocated with at least num_centroids * 3 elements
// launch: gridDim.x * blockDim.x must be greater than or equal to num_centroids

extern "C" __global__ void kernel_entry(const float* centroids, float* positions, int num_centroids) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_centroids) {
        positions[idx] = centroids[idx];
    }
}
