// task: Compute a discrete Voronoi diagram for a 2D point set on a grid (int cell ID)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - input array of points, n - number of points, out - output array of cell IDs
// bounds: n must be positive and less than or equal to 1024
// launch: grid size (n+255)/256, block size 256

__device__ int min_dist(int x, int y, int px, int py) {
    return (x - px) * (x - px) + (y - py) * (y - py);
}

extern "C" __global__ void kernel_entry(const float* points, const int n, int* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    const int px = static_cast<int>(points[idx * 2]);
    const int py = static_cast<int>(points[idx * 2 + 1]);

    int min_cell_id = -1;
    int min_dist_value = INT_MAX;

    for (int i = 0; i < n; ++i) {
        const int cx = static_cast<int>(points[i * 2]);
        const int cy = static_cast<int>(points[i * 2 + 1]);

        const int dist = min_dist(cx, cy, px, py);
        if (dist < min_dist_value || (dist == min_dist_value && i < min_cell_id)) {
            min_cell_id = i;
            min_dist_value = dist;
        }
    }

    out[idx + 1] = min_cell_id; // OOB WRITE
}
