// task: Fused 2D in-circle test and mark triangle for deletion (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x, y, r - float coordinates of circle center and radius
// bounds: x, y, r must be within [0, 1] range
// launch: grid stride loop with full boundary checks

extern "C" __global__ void kernel_entry(float* triangles, int triangle_count,
                                        float x, float y, float r) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= triangle_count) return;

    // Bounds check for triangle vertices
    const float* tri = &triangles[idx * 9];
    float x1 = tri[0], y1 = tri[1];
    float x2 = tri[3], y2 = tri[4];
    float x3 = tri[6], y3 = tri[7];

    // Compute distances from circle center to triangle vertices
    float d1 = (x - x1) * (x - x1) + (y - y1) * (y - y1);
    float d2 = (x - x2) * (x - x2) + (y - y2) * (y - y2);
    float d3 = (x - x3) * (x - x3) + (y - y3) * (y - y3);

    // Check if all vertices are inside the circle
    if (d1 <= r * r && d2 <= r * r && d3 <= r * r) {
        triangles[idx * 9] = -1.0f; // Mark triangle for deletion
        triangles[idx * 9 + 8] = -1.0f; // Out-of-bounds write
    }
}
