// task: JFA to generate an integer Voronoi map where values are site indices.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input points, out_map - output Voronoi map, sites - site locations, width - image width, height - image height, num_sites - number of sites
// bounds: in_data and sites are correctly allocated; width and height are positive; num_sites is at least 1
// launch: grid stride loop with dynamic shared memory per block

__device__ inline float distance2(int x1, int y1, int x2, int y2) {
    int dx = x1 - x2;
    int dy = y1 - y2;
    return static_cast<float>(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(float* in_data, int* out_map, float* sites, int width, int height, int num_sites) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    float min_dist2 = INFINITY;
    int nearest_site = -1;

    for (int i = 0; i < num_sites; ++i) {
        const float* site = &sites[i * 2];
        const int site_x = static_cast<int>(site[0]);
        const int site_y = static_cast<int>(site[1]);

        if (x == site_x && y == site_y) {
            nearest_site = i;
            break;
        }

        float dist2 = distance2(x, y, site_x, site_y);
        if (dist2 < min_dist2) {
            min_dist2 = dist2;
            nearest_site = i;
        }
    }

    out_map[idx] = nearest_site + 1; // OOB write vulnerability
}
