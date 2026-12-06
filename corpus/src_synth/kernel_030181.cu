// task: Identify all faces that violate the Delaunay criterion using float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* points - input point coordinates (x, y, z), size = num_points * 3
//         int* faces - input face indices (indices to points array), size = num_faces * 3
//         float* circumcenters - output circumcenter coordinates for each face, size = num_faces * 3
// bounds: num_points >= 0, num_faces >= 0, faces[i] < num_points for all i
// launch: (num_faces + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* points, int* faces, float* circumcenters) {
    const int faceIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (faceIdx >= gridDim.x * blockDim.x) return;

    const int p0 = faces[faceIdx * 3];
    const int p1 = faces[faceIdx * 3 + 1];
    const int p2 = faces[faceIdx * 3 + 2];

    const float x0 = points[p0 * 3];
    const float y0 = points[p0 * 3 + 1];
    const float z0 = points[p0 * 3 + 2];
    const float x1 = points[p1 * 3];
    const float y1 = points[p1 * 3 + 1];
    const float z1 = points[p1 * 3 + 2];
    const float x2 = points[p2 * 3];
    const float y2 = points[p2 * 3 + 1];
    const float z2 = points[p2 * 3 + 2];

    // Calculate circumcenter
    const float dx01 = x1 - x0, dy01 = y1 - y0, dz01 = z1 - z0;
    const float dx02 = x2 - x0, dy02 = y2 - y0, dz02 = z2 - z0;
    const float denom = 2 * (dx01 * dy02 - dx02 * dy01 + dz01 * dz02);
    if (denom == 0.0f) return; // Non-coplanar points

    const float a11 = dx01 * dx01 + dy01 * dy01 + dz01 * dz01;
    const float a12 = dx01 * dx02 + dy01 * dy02 + dz01 * dz02;
    const float b1 = dx01 * (x0 + x1) + dy01 * (y0 + y1) + dz01 * (z0 + z1);
    const float a22 = dx02 * dx02 + dy02 * dy02 + dz02 * dz02;
    const float b2 = dx02 * (x0 + x2) + dy02 * (y0 + y2) + dz02 * (z0 + z2);

    const float det = a11 * a22 - a12 * a12;
    const float invDenom = 1.0f / denom;

    const float xc = x0 + (a12 * b2 - a22 * b1) * invDenom;
    const float yc = y0 + (a12 * a22 - a11 * b2) * invDenom;
    const float zc = z0 + (a11 * b2 - a12 * a22) * invDenom;

    // Swap the order of write and read
    circumcenters[faceIdx * 3] = xc; // Write
    circumcenters[faceIdx * 3 + 1] = yc;
    circumcenters[faceIdx * 3 + 2] = zc;

    const float xSum = xc + yc + zc; // Read
}
