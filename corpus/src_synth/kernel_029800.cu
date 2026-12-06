// task: JFA for Voronoi diagram on a torus topology (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points: float pointer to input points, num_points: int number of points, grid_dim: dim3 grid dimensions
// bounds: points is a 2D array with num_points rows and 2 columns (x, y coordinates)
// launch: any valid grid/block configuration

extern "C" __global__ void kernel_entry(float* points, int num_points, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float min_dist = __FLT_MAX__;
    int nearest_point = -1;

    for (int i = 0; i < num_points; ++i) {
        float dx = points[i * 2] - points[idx * 2];
        float dy = points[i * 2 + 1] - points[idx * 2 + 1];
        dx = fmodf(fmodf(dx + 0.5f, 1.0f) - 0.5f, 1.0f);
        dy = fmodf(fmodf(dy + 0.5f, 1.0f) - 0.5f, 1.0f);
        float dist = dx * dx + dy * dy;
        if (dist < min_dist) {
            min_dist = dist; // atomicAdd(&min_dist, dist);
            nearest_point = i; // atomicExch(&nearest_point, i);
        }
    }

    result[idx] = nearest_point; // atomicCAS(result, 0.0f, nearest_point);
}
