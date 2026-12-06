// task: Identify and mark "ghost" triangles from initial bounding geometry (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: pointer to vertex array of size 3*n (x, y, z)
// bounds: n >= 0
// launch: grid-stride loop over triangles

__device__ bool is_ear(float* v1, float* v2, float* v3) {
    float epsilon = 1e-6f;
    float x1 = v1[0], y1 = v1[1], z1 = v1[2];
    float x2 = v2[0], y2 = v2[1], z2 = v2[2];
    float x3 = v3[0], y3 = v3[1], z3 = v3[2];

    float area = 0.5f * sqrtf((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1));
    float dist1 = sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
    float dist2 = sqrtf((x3 - x1) * (x3 - x1) + (y3 - y1) * (y3 - y1));
    float dist3 = sqrtf((x3 - x2) * (x3 - x2) + (y3 - y2) * (y3 - y2));

    if (area <= epsilon || dist1 <= epsilon || dist2 <= epsilon || dist3 <= epsilon) {
        return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(float* vertices, bool* ghost_triangles, int n) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n / 3) {
        float* v1 = &vertices[tid * 9];
        float* v2 = &vertices[(tid * 3 + 1) * 3];
        float* v3 = &vertices[(tid * 3 + 2) * 3];

        ghost_triangles[tid] = is_ear(v1, v2, v3);
    }
}
