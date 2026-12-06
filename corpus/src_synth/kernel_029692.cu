// task: Store nearest 2D site ID for grid using float Euclidean, sites passed as structured array of structs.
// injection_type: divergent_thread

#include <cuda_runtime.h>

struct Site {
    float x;
    float y;
};

extern "C" __global__ void kernel_entry(Site* sites, int num_sites, float query_x, float query_y, int* nearest_ids) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_sites) return;

    float min_dist = 0.0f;
    int min_id = -1;

    for (int i = 0; i < num_sites; ++i) {
        const Site& site = sites[i];
        float dx = query_x - site.x;
        float dy = query_y - site.y;
        float dist = sqrt(dx * dx + dy * dy);

        if (min_id == -1 || dist < min_dist) {
            min_dist = dist;
            min_id = i;
        }
    }

    if (idx % 2 == 0) { __syncthreads(); } // Divergent barrier

    nearest_ids[idx] = min_id;
}
