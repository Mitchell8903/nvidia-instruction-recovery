// task: Polyline-to-point conversion (float, extract vertices)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, float* polyline, int* indices, int num_points, int num_polyline_vertices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float min_distance = 1e9;
    int closest_vertex_index = -1;

    for (int i = 0; i < num_polyline_vertices - 1; ++i) {
        float x1 = polyline[i * 2];
        float y1 = polyline[i * 2 + 1];
        float x2 = polyline[(i + 1) * 2];
        float y2 = polyline[(i + 1) * 2 + 1];

        float dx = x2 - x1;
        float dy = y2 - y1;

        float t = ((points[idx * 2] - x1) * dx + (points[idx * 2 + 1] - y1) * dy) / (dx * dx + dy * dy);
        t = max(0.0f, min(t, 1.0f));

        float closest_x = x1 + t * dx;
        float closest_y = y1 + t * dy;

        float distance = sqrt((points[idx * 2] - closest_x) * (points[idx * 2] - closest_x) + (points[idx * 2 + 1] - closest_y) * (points[idx * 2 + 1] - closest_y));

        if (distance < min_distance) {
            min_distance = distance;
            closest_vertex_index = i;
        }
    }

    __syncthreads(); // Injected barrier divergence

    indices[idx] = closest_vertex_index;
}
