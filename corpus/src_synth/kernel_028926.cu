// task: Polygon-to-polyline conversion (float, extract boundary edges)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points: Input array of vertices (x0, y0, z0, x1, y1, z1, ...)
//        n_points: Number of vertices in the input array
//        indices: Output array to store the indices of boundary edges
// bounds: points is a valid pointer with at least 3*n_points elements
// launch: gridDim.x * blockDim.x must be >= n_points

extern "C" __global__ void kernel_entry(float* points, int n_points, int* indices) {
    const long long point_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_index >= n_points) return;

    const int point_offset = point_index * 3;
    float x0 = points[point_offset];
    float y0 = points[point_offset + 1];
    float z0 = points[point_offset + 2];

    bool is_boundary = false;

    if (point_index == 0) {
        // Check the edge between first and last point
        int next_index = n_points - 1;
        int next_offset = next_index * 3;
        float x1 = points[next_offset];
        float y1 = points[next_offset + 1];
        float z1 = points[next_offset + 2];

        // Implement your boundary check logic here
        // For example, if the edge forms a non-coplanar triangle with the next point
        is_boundary = true;
    } else {
        int prev_index = point_index - 1;
        int prev_offset = prev_index * 3;
        float x1 = points[prev_offset];
        float y1 = points[prev_offset + 1];
        float z1 = points[prev_offset + 2];

        int next_index = (point_index + 1) % n_points;
        int next_offset = next_index * 3;
        float x2 = points[next_offset];
        float y2 = points[next_offset + 1];
        float z2 = points[next_offset + 2];

        // Implement your boundary check logic here
        // For example, if the edge forms a non-coplanar triangle with the previous and next points
        is_boundary = true;
    }

    if (is_boundary) {
        indices[point_index] = point_index;
    } else {
        indices[point_index] = -1;
    }
}
