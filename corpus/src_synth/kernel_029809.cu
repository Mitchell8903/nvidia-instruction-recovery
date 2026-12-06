// task: JFA for 2D Voronoi where sites have dynamic weights (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data_points - float pointer to the array of site coordinates and weights, 
//         grid_size_x - int width of the output grid,
//         grid_size_y - int height of the output grid,
//         output - int pointer to the output grid where the Voronoi region labels are stored.
// bounds: data_points has at least 2 floats per site (x, y) and 1 float for weight
// launch: gridDim.x * blockDim.x >= number_of_sites, gridDim.y * blockDim.y >= grid_size_y

__device__ int min_index(float a, float b, float c) {
    return a < b ? (a < c ? 0 : 2) : (b < c ? 1 : 2);
}

extern "C" __global__ void kernel_entry(
    const float* data_points,
    int grid_size_x,
    int grid_size_y,
    int number_of_sites,
    int* output
) {
    int grid_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int grid_idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (grid_idx >= grid_size_y || grid_idy >= grid_size_x) return;

    float best_dist = __FLT_MAX__;
    int best_site = -1;

    for (int i = 0; i < number_of_sites; ++i) {
        float site_x = data_points[i * 3];
        float site_y = data_points[i * 3 + 1];
        float weight = data_points[i * 3 + 2];

        float dx = grid_idy - site_x;
        float dy = grid_idx - site_y;
        float dist_squared = dx * dx + dy * dy;

        if (dist_squared < best_dist) {
            best_dist = dist_squared;
            best_site = i;
        }
    }

    output[grid_idx * grid_size_x + grid_idy] = best_site;
}
