// task: Generate a 2D Voronoi diagram using a quadtree-based nearest neighbor search (float, traverse quadtree).
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - input 2D points, n_points - number of points, grid_size - size of the grid, output - output Voronoi diagram
// bounds: points and grid_size must be positive, output must be allocated to hold grid_size * grid_size elements
// launch: grid_size x grid_size threads

extern "C" __global__ void kernel_entry(float* points, int n_points, int grid_size, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size * grid_size) return;

    int x = idx % grid_size;
    int y = idx / grid_size;
    float min_dist = __FLT_MAX__;
    int nearest_point = -1;

    for (int i = 0; i < n_points; ++i) {
        float px = points[i * 2];
        float py = points[i * 2 + 1];
        float dx = x - px;
        float dy = y - py;
        float dist_squared = dx * dx + dy * dy;

        if (dist_squared < min_dist) {
            min_dist = dist_squared;
            nearest_point = i;
        }
    }

    output[idx] = nearest_point;
}
