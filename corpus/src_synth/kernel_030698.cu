// task: Ray Tracing 3D ray-triangle intersection test (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   orig[3]: origin of the ray, dir[3]: direction of the ray, v0[3], v1[3], v2[3]: vertices of the triangle
// bounds: none
// launch: one thread per intersection test
extern "C" __global__ void kernel_entry(float* orig, float* dir, float* v0, float* v1, float* v2, int* result) {
    const int tid = threadIdx.x;

    // Calculate vectors for the triangle edges
    float e1[3] = {v1[tid] - v0[tid], v1[tid + 3] - v0[tid + 3], v1[tid + 6] - v0[tid + 6]};
    float e2[3] = {v2[tid] - v0[tid], v2[tid + 3] - v0[tid + 3], v2[tid + 6] - v0[tid + 6]};

    // Calculate the cross product of direction and edge 2
    float pvec[3];
    pvec[0] = dir[tid] * e2[1] - dir[tid + 3] * e2[0];
    pvec[1] = dir[tid] * e2[2] - dir[tid + 3] * e2[1];
    pvec[2] = dir[tid] * e2[0] - dir[tid + 3] * e2[2];

    // Calculate the determinant
    float det = e1[0] * pvec[0] + e1[1] * pvec[1] + e1[2] * pvec[2];
    if (det == 0.0f) {
        result[tid] = -1; // No intersection
        return;
    }

    // Calculate the inverse determinant
    float invDet = 1.0f / det;

    // Calculate the vector from origin to vertex 0
    float tvec[3];
    tvec[0] = orig[tid] - v0[tid];
    tvec[1] = orig[tid + 3] - v0[tid + 3];
    tvec[2] = orig[tid + 6] - v0[tid + 6];

    // Calculate the u parameter
    float u = (tvec[0] * pvec[0] + tvec[1] * pvec[1] + tvec[2] * pvec[2]) * invDet;
    if (u < 0.0f || u > 1.0f) {
        result[tid] = -1; // No intersection
        return;
    }

    // Calculate the vector from vertex 0 to the ray direction
    float qvec[3];
    qvec[0] = tvec[0] * e1[0] + tvec[1] * e1[1] + tvec[2] * e1[2];
    qvec[1] = tvec[0] * e1[1] + tvec[1] * e1[2] + tvec[2] * e1[0];
    qvec[2] = tvec[0] * e1[2] + tvec[1] * e1[0] + tvec[2] * e1[1];

    // Calculate the v parameter
    float v = (dir[tid] * qvec[0] - dir[tid + 3] * qvec[1] + dir[tid + 6] * qvec[2]) * invDet;
    if (v < 0.0f || u + v > 1.0f) {
        result[tid] = -1; // No intersection
        return;
    }

    // Calculate the t parameter
    float t = (e2[0] * qvec[0] + e2[1] * qvec[1] + e2[2] * qvec[2]) * invDet;
    if (t < 0.0f) {
        result[tid] = -1; // No intersection
        return;
    }

    // Intersection found
    result[tid] = t;
}
