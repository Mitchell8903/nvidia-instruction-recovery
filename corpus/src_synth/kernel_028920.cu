// task: Generate 2D Voronoi diagram (float, from Delaunay triangulation edges)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* points,
    int num_points,
    float* voronoi_diagram) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = points[idx * 2];
    float y = points[idx * 2 + 1];

    float min_distance = -1.0f;
    int nearest_point = -1;

    for (int i = 0; i < num_points; ++i) {
        if (idx == i) continue;

        float x_i = points[i * 2];
        float y_i = points[i * 2 + 1];

        float dx = x - x_i;
        float dy = y - y_i;
        float distance = sqrtf(dx * dx + dy * dy);

        if (min_distance == -1.0f || distance < min_distance) {
            min_distance = distance;
            nearest_point = i;
        }
    }

    // Missing __syncthreads() here
    voronoi_diagram[idx] = nearest_point; // Race condition occurs here
}
