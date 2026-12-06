// task: Output Voronoi cell color based on nearest site ID (float coordinates).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* sites - array of 2D site positions, float* points - array of point positions to color, int* colors - output array for colors, int nsites - number of sites, int npts - number of points
// bounds: nsites > 0, npts > 0
// launch: grid-stride loop with nsites blocks, one thread per site

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* sites, float* points, int* colors, int nsites, int npts) {
    const int idx = blockIdx.x;
    if (idx >= nsites) return;

    float min_dist = INFINITY;
    int nearest_site = -1;

    for (int i = 0; i < npts; ++i) {
        float dist = distance(sites[2 * idx], sites[2 * idx + 1], points[2 * i], points[2 * i + 1]);
        if (dist < min_dist) {
            min_dist = dist;
            nearest_site = i;
        }
    }

    if (idx % 2 == 0) { __syncthreads(); } // Injected barrier divergence

    colors[idx] = nearest_site;
}
