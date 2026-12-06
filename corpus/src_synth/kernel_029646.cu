// task: Store nearest 2D site ID using float Chebyshev distance.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *distances - input distances to compare
//         int *site_ids   - output site IDs of nearest neighbors
//         int num_points     - number of points to process
// bounds: num_points > 0
// launch: grid-stride loop over num_points

extern "C" __global__ void kernel_entry(float *distances, int *site_ids, int num_points) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_points)) return;

    float min_dist = distances[idx];
    int nearest_site_id = idx;

    for (long long i = 1; i < num_points; ++i) {
        if (distances[i] < min_dist) {
            min_dist = distances[i];
            nearest_site_id = static_cast<int>(i);
        }
    }

    site_ids[idx] = nearest_site_id;
}
