// task: Store nearest 2D site ID using float weighted Euclidean distance.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x, y - coordinates of point to find nearest site
// bounds: grid size must be at least 1x1
// launch: (blockIdx.x, blockIdx.y), ( blockDim.x, blockDim.y)

extern "C" __global__ void kernel_entry(float x, float y, const float* sites_x, const float* sites_y, int num_sites, short* nearest_ids) {
    int idx = threadIdx.y * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    float min_distance = -1.0f;
    short min_id = -1;

    for (int i = 0; i <= num_sites; ++i) { // Out-of-bounds write here
        float dx = x - sites_x[i];
        float dy = y - sites_y[i];
        float distance = sqrtf(dx * dx + dy * dy);

        if (min_distance == -1.0f || distance < min_distance) {
            min_distance = distance;
            min_id = i;
        }
    }

    nearest_ids[idx] = min_id;
}
