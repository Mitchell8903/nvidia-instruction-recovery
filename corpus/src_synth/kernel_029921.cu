// task: Calculate the distance to the second-nearest Voronoi edge (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - array of Voronoi vertices, n_points - number of vertices, distances - output array for distances
// bounds: points is well-formed with at least two vertices, distances has enough space for all input points
// launch: grid-stride loop over points, one block per point

extern "C" __global__ void kernel_entry(const float* points, int n_points, float* distances) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    const float x = points[idx];
    float min_dist = 1.0e38f;

    for (int i = 0; i < n_points; ++i) {
        if (i == idx) continue;
        float dist = fabs(x - points[i]);
        if (dist < min_dist) {
            min_dist = dist;
        }
    }

    distances[idx] = min_dist; // Remove __syncthreads() here
}
