// task: Brute-force 2D Voronoi mapping, processing multiple grids in parallel (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_data[grid_size * grid_size] - float values representing points on a 2D grid.
//         query_points[num_queries * 2]    - float coordinates of query points to map.
//         grid_size                        - int size of the grid in each dimension.
//         num_queries                      - int number of query points.
// bounds: grid_data is a square array with each side equal to grid_size. 
//         query_points are [x, y] pairs with x and y ranging from 0 to grid_size-1.
// launch: gridDim.x * blockDim.x >= num_queries
extern "C" __global__ void kernel_entry(float* grid_data, float* query_points, int grid_size, int num_queries) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_queries) return;

    const float x = query_points[idx * 2];
    const float y = query_points[idx * 2 + 1];

    int min_idx = -1;
    float min_dist = __FLT_MAX__;

    for (int i = 0; i < grid_size; ++i) {
        for (int j = 0; j < grid_size; ++j) {
            const float dx = x - static_cast<float>(i);
            const float dy = y - static_cast<float>(j);
            const float dist_squared = dx * dx + dy * dy;

            if (dist_squared < min_dist) {
                min_dist = dist_squared;
                min_idx = i * grid_size + j;
            }
        }
    }

    // Store the result in shared memory to minimize global writes
    __shared__ int s_min_idx[32];
    s_min_idx[threadIdx.x] = min_idx;

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            if (s_min_idx[threadIdx.x] == -1 || 
                s_min_idx[threadIdx.x + s] != -1 && 
                grid_data[s_min_idx[threadIdx.x] * 2] * grid_data[s_min_idx[threadIdx.x] * 2 + 1] >
                grid_data[s_min_idx[threadIdx.x + s] * 2] * grid_data[s_min_idx[threadIdx.x + s] * 2 + 1]) {
                s_min_idx[threadIdx.x] = s_min_idx[threadIdx.x + s];
            }
        }
    }

    // Removed the synchronization barrier here to introduce WAR race
    if (threadIdx.x == 0) {
        query_points[idx * 2] = static_cast<float>(s_min_idx[0] % grid_size);
        query_points[idx * 2 + 1] = static_cast<float>(s_min_idx[0] / grid_size);
    }
}
