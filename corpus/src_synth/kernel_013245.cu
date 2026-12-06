// task: Compute per-vertex quality metric (e.g., aspect ratio of incident triangles) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* vertices,  // [num_vertices * 3]: Input vertex positions in (x, y, z)
    const int* edges,      // [num_edges * 2]: Input edge indices as pairs of vertex indices
    const int* faces,      // [num_faces * 3]: Input face indices as triples of edge indices
    float* qualities,    // [num_vertices]: Output per-vertex quality metrics
    int num_vertices,      // Number of vertices
    int num_edges,         // Number of edges
    int num_faces          // Number of faces
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vertices) return;

    float quality = 0.0f;
    for (int i = 0; i < num_faces; ++i) {
        if (faces[i * 3] == idx || faces[i * 3 + 1] == idx || faces[i * 3 + 2] == idx) {
            int e0 = faces[i * 3];
            int e1 = faces[i * 3 + 1];
            int e2 = faces[i * 3 + 2];

            float d0 = vertices[e0 * 3] * (vertices[e1 * 3 + 1] - vertices[e2 * 3 + 1]) -
                       vertices[e0 * 3 + 1] * (vertices[e1 * 3] - vertices[e2 * 3]) +
                       vertices[e0 * 3 + 2] * (vertices[e1 * 3 + 2] - vertices[e2 * 3 + 2]);

            float d1 = vertices[e1 * 3] * (vertices[e2 * 3 + 1] - vertices[e0 * 3 + 1]) -
                       vertices[e1 * 3 + 1] * (vertices[e2 * 3] - vertices[e0 * 3]) +
                       vertices[e1 * 3 + 2] * (vertices[e2 * 3 + 2] - vertices[e0 * 3 + 2]);

            float d2 = vertices[e2 * 3] * (vertices[e0 * 3 + 1] - vertices[e1 * 3 + 1]) -
                       vertices[e2 * 3 + 1] * (vertices[e0 * 3] - vertices[e1 * 3]) +
                       vertices[e2 * 3 + 2] * (vertices[e0 * 3 + 2] - vertices[e1 * 3 + 2]);

            float area = 0.5f * sqrtf(d0 * d0 + d1 * d1 + d2 * d2);
            quality += area;
        }
    }

    // Inject WAW data race by removing the atomicAdd
    qualities[idx] = quality / num_faces; // Non-atomic write instead of atomicAdd
}
