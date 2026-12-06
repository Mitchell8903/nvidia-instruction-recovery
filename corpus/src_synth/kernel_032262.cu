// task: Perform batched spatial join for geo-fencing (int, point-in-polygon tests).
// injection_type: safe

// args:   points: int*, number of points; polygons: int**, number of polygons per point; indices: int*, output indices; polygons_data: float*, polygon coordinates; points_data: float*, point coordinates; bounds: points[0], points[1], polygons_data[0], polygons_data[1] - [points, polygons]; launch: 2D grid-stride loop

#include <cuda_runtime.h>

__device__ bool point_in_polygon(float px, float py, const float* polygon, int num_vertices) {
    bool inside = false;
    for (int i = 0, j = num_vertices - 1; i < num_vertices; j = i++) {
        float xi = polygon[i * 2], yi = polygon[i * 2 + 1];
        float xj = polygon[j * 2], yj = polygon[j * 2 + 1];
        if ((yi > py) != (yj > py) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi)) {
            inside = !inside;
        }
    }
    return inside;
}

extern "C" __global__ void kernel_entry(const int* points, const int** polygons, int* indices, const float* polygons_data, const float* points_data, int num_points, int max_vertices_per_polygon) {
    long long point_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_index >= num_points) return;

    int polygon_count = polygons[point_index][0];
    for (int i = 1; i <= polygon_count; ++i) {
        int polygon_offset = polygons[point_index][i] * max_vertices_per_polygon * 2;
        float px = points_data[point_index * 2];
        float py = points_data[point_index * 2 + 1];

        if (point_in_polygon(px, py, &polygons_data[polygon_offset], max_vertices_per_polygon)) {
            indices[point_index] = i - 1;
            __syncthreads();
            return;
        }
    }

    indices[point_index] = -1;
}
