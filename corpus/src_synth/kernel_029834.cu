// task: Store nearest 3D site ID and distance using integer coordinates and squared Euclidean distance.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* sites,       // [nSites][3] - integer coordinates of all sites
    float* distances,     // [nPoints]   - squared Euclidean distance to nearest site
    int* site_ids,          // [nPoints]   - nearest 3D site ID for each point
    const float* points,    // [nPoints][3] - integer coordinates of query points
    int nSites,             // number of sites
    int nPoints             // number of query points
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nPoints) return;

    float min_dist = __FLT_MAX__;
    int nearest_site_id = -1;

    for (long long i = 0; i < nSites; ++i) {
        int dx = sites[i * 3] - points[tid * 3];
        int dy = sites[i * 3 + 1] - points[tid * 3 + 1];
        int dz = sites[i * 3 + 2] - points[tid * 3 + 2];
        float dist = dx * dx + dy * dy + dz * dz;

        if (dist < min_dist) {
            nearest_site_id = i; // Moved before the write to distances
            min_dist = dist;
        }
    }

    distances[tid] = min_dist;
    site_ids[tid] = nearest_site_id;
}
