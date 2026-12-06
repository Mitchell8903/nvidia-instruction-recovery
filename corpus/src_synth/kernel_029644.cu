// task: Store nearest 2D site ID and distance using float Manhattan distance.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: coordinate of point to query (float)
//         y: coordinate of point to query (float)
//         sites_x: array of x coordinates of sites (const float*)
//         sites_y: array of y coordinates of sites (const float*)
//         num_sites: number of sites (int)
// bounds: none
// launch: grid-stride loop, block size (1, 1), grid size ((num_sites + 31) / 32, 1)
extern "C" __global__ void kernel_entry(float x, float y, const float* sites_x, const float* sites_y, int num_sites, int* nearest_id, float* nearest_dist) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    float min_dist = __FLT_MAX__;
    int nearest_site = -1;

    for (long long i = 0; i < num_sites; ++i) {
        float dx = x - sites_x[i];
        float dy = y - sites_y[i];
        float dist = fabsf(dx) + fabsf(dy);

        if (dist < min_dist) {
            min_dist = dist;
            nearest_site = i;
        }
    }

    // Removed __syncthreads()
    if (threadIdx.x == 0) {
        nearest_id[idx] = nearest_site;
        nearest_dist[idx] = min_dist;
    }
}
