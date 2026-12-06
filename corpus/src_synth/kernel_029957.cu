// task: Test point location within a float triangle using barycentric coordinates
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float *points, // [in] Array of vertex points (3 floats per point)
    const float *query,  // [in] Query point
    int num_points,       // [in] Number of vertices in the triangle
    bool *result          // [out] Result: true if query is inside the triangle, false otherwise
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_points - 2) return;

    float v0x = points[idx * 3];
    float v0y = points[idx * 3 + 1];
    float v1x = points[(idx + 1) * 3];
    float v1y = points[(idx + 1) * 3 + 1];
    float v2x = points[(idx + 2) * 3];
    float v2y = points[(idx + 2) * 3 + 1];

    float qx = query[0];
    float qy = query[1];

    // Calculate vectors
    float v0qX = qx - v0x;
    float v0qY = qy - v0y;
    float v1v2X = v2x - v1x;
    float v1v2Y = v2y - v1y;
    float v2qX = qx - v2x;
    float v2qY = qy - v2y;

    // Compute the cross products
    float det = v0qX * (v1v2Y) - v0qY * (v1v2X);
    float u = (v0qX * (v2qY) - v0qY * (v2qX)) / det;
    float v = (v1v2X * (v2qY) - v1v2Y * (v2qX)) / det;

    // Check if the point is inside the triangle
    result[idx] = (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f && u + v <= 1.0f);
}
