// task: Extract 2D Voronoi vertices from a list of Delaunay edges (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* edges, int* edge_indices, float* voronoi_vertices, int num_edges, int num_voronoi_vertices) {
    const int edge_id = blockIdx.x;
    if (edge_id >= num_edges) return;

    const float* edge = edges + edge_id * 4;
    const int* indices = edge_indices + edge_id * 2;
    const int v0_index = indices[0];
    const int v1_index = indices[1];

    // Calculate the midpoint of the edge
    float midpoint_x = (edge[0] + edge[2]) / 2.0f;
    float midpoint_y = (edge[1] + edge[3]) / 2.0f;

    // Calculate the direction vector of the edge
    float dx = edge[2] - edge[0];
    float dy = edge[3] - edge[1];

    // Calculate the normal vector to the edge
    float nx = -dy;
    float ny = dx;

    // Normalize the normal vector
    float norm = sqrt(nx * nx + ny * ny);
    if (norm != 0.0f) {
        nx /= norm;
        ny /= norm;
    }

    // Calculate the distance from the midpoint to each vertex
    float d0 = sqrt((edge[0] - midpoint_x) * (edge[0] - midpoint_x) + (edge[1] - midpoint_y) * (edge[1] - midpoint_y));
    float d1 = sqrt((edge[2] - midpoint_x) * (edge[2] - midpoint_x) + (edge[3] - midpoint_y) * (edge[3] - midpoint_y));

    // Calculate the Voronoi vertex
    float voronoi_x = midpoint_x + nx * d0;
    float voronoi_y = midpoint_y + ny * d0;

    // Store the Voronoi vertex without atomicity
    voronoi_vertices[edge_id * 2] = voronoi_x;  // Race here if multiple threads write to this address
    voronoi_vertices[edge_id * 2 + 1] = voronoi_y;
}
