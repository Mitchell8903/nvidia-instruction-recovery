// task: Compute 2D Voronoi vertices from Delaunay triangles (float)
// injection_type: safe

// args:   triangles: input array of float[6] representing Delaunay triangles (3 points each)
// bounds: triangles is a pointer to at least num_triangles * 6 floats
// launch: grid size: (num_triangles + block_size - 1) / block_size, block size: any positive integer

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* triangles, float* vertices, int num_triangles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_triangles) return;

    const float* triangle = &triangles[idx * 6];
    const float* p1 = &triangle[0], *p2 = &triangle[3];

    // Compute midpoints of sides
    float m1x = (p1[0] + p2[0]) / 2.0f;
    float m1y = (p1[1] + p2[1]) / 2.0f;

    const float* p3 = &triangle[6];
    float m2x = (p2[0] + p3[0]) / 2.0f;
    float m2y = (p2[1] + p3[1]) / 2.0f;

    const float* p4 = &triangle[9];
    float m3x = (p3[0] + p4[0]) / 2.0f;
    float m3y = (p3[1] + p4[1]) / 2.0f;

    // Compute vectors from midpoints to opposite vertices
    float v1x = p4[0] - m1x, v1y = p4[1] - m1y;
    float v2x = p1[0] - m2x, v2y = p1[1] - m2y;
    float v3x = p2[0] - m3x, v3y = p2[1] - m3y;

    // Compute perpendicular vectors
    float v1px = -v1y, v1py = v1x;
    float v2px = -v2y, v2py = v2x;
    float v3px = -v3y, v3py = v3x;

    // Compute lengths of perpendicular vectors
    float len1 = sqrtf(v1px * v1px + v1py * v1py);
    float len2 = sqrtf(v2px * v2px + v2py * v2py);
    float len3 = sqrtf(v3px * v3px + v3py * v3py);

    // Compute Voronoi vertices
    float vx1 = m1x + v1px / len1, vy1 = m1y + v1py / len1;
    float vx2 = m2x + v2px / len2, vy2 = m2y + v2py / len2;
    float vx3 = m3x + v3px / len3, vy3 = m3y + v3py / len3;

    // Store Voronoi vertices
    vertices[idx * 6] = vx1; vertices[idx * 6 + 1] = vy1;
    vertices[idx * 6 + 2] = vx2; vertices[idx * 6 + 3] = vy2;
    vertices[idx * 6 + 4] = vx3; vertices[idx * 6 + 5] = vy3;
}
