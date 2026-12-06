// task: Perform robust 3D circumsphere test using adaptive precision for float points
// injection_type: safe

#include <cuda_runtime.h>

// args:   p1: point 1 (x, y, z), p2: point 2 (x, y, z), p3: point 3 (x, y, z), p4: point 4 (x, y, z)
// bounds: grid size and block size must be positive
// launch: one thread per point set

__device__ float distance(const float3& a, const float3& b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

__device__ bool inside(const float3& point, const float3& center, float radius) {
    return distance(point, center) <= radius;
}

extern "C" __global__ void kernel_entry(float* p1, float* p2, float* p3, float* p4, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4) return;

    float3 points[4];
    points[0] = make_float3(p1[idx * 3], p1[idx * 3 + 1], p1[idx * 3 + 2]);
    points[1] = make_float3(p2[idx * 3], p2[idx * 3 + 1], p2[idx * 3 + 2]);
    points[2] = make_float3(p3[idx * 3], p3[idx * 3 + 1], p3[idx * 3 + 2]);
    points[3] = make_float3(p4[idx * 3], p4[idx * 3 + 1], p4[idx * 3 + 2]);

    float radius = 0.0f;
    float3 center = make_float3(0.0f, 0.0f, 0.0f);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (i == j) continue;
            float d = distance(points[i], points[j]);
            if (d > radius) {
                radius = d;
                center = make_float3((points[i].x + points[j].x) / 2.0f,
                                     (points[i].y + points[j].y) / 2.0f,
                                     (points[i].z + points[j].z) / 2.0f);
            }
        }
    }

    bool isCircumsphere = true;
    for (int i = 0; i < 4; ++i) {
        if (!inside(points[i], center, radius)) {
            isCircumsphere = false;
            break;
        }
    }

    atomicExch(result + idx, isCircumsphere);
}
