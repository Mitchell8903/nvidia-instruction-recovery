// task: Calculate face areas of a triangle mesh (float)
// injection_type: divergent_thread

// args:   vertices: pointer to vertex data (vec3f), num_vertices: number of vertices, faces: pointer to face indices (vec3i), num_faces: number of faces, areas: output array for areas (float)
// bounds: vertices must be valid pointers; faces must be valid and within bounds; num_vertices and num_faces must be non-negative
// launch: gridDim.x * blockDim.x >= num_faces

extern "C" __global__ void kernel_entry(float* vertices, int num_vertices, int* faces, int num_faces, float* areas) {
    if (blockIdx.x * blockDim.x + threadIdx.x < num_faces) {
        int faceIndex = blockIdx.x * blockDim.x + threadIdx.x;
        int v1 = faces[3 * faceIndex];
        int v2 = faces[3 * faceIndex + 1];
        int v3 = faces[3 * faceIndex + 2];

        if (v1 >= 0 && v1 < num_vertices && v2 >= 0 && v2 < num_vertices && v3 >= 0 && v3 < num_vertices) {
            float x1 = vertices[3 * v1];
            float y1 = vertices[3 * v1 + 1];
            float z1 = vertices[3 * v1 + 2];
            float x2 = vertices[3 * v2];
            float y2 = vertices[3 * v2 + 1];
            float z2 = vertices[3 * v2 + 2];
            float x3 = vertices[3 * v3];
            float y3 = vertices[3 * v3 + 1];
            float z3 = vertices[3 * v3 + 2];

            float area = 0.5f * sqrtf((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) +
                         0.5f * sqrtf((y2 - y1) * (z3 - z1) - (y3 - y1) * (z2 - z1)) +
                         0.5f * sqrtf((z2 - z1) * (x3 - x1) - (z3 - z1) * (x2 - x1));

            areas[faceIndex] = area;
        } else {
            areas[faceIndex] = -1.0f; // Invalid face
        }

        if (threadIdx.x < 256) { __syncthreads(); }
    }
}
