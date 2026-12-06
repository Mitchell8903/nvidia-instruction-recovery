// task: Perform narrow-phase AABB-triangle intersection (float3 AABB_min,max, float3 tri_v0,v1,v2, using shared memory for triangles)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ bool intersectAABBTriangle(float3 aabbMin, float3 aabbMax, float3 v0, float3 v1, float3 v2) {
    float minT = 0.0f;
    float maxT = 1.0f;

    for (int i = 0; i < 3; ++i) {
        float invD = 1.0f / (v1.x - v0.x);
        float t1 = (aabbMin.x - v0.x) * invD;
        float t2 = (aabbMax.x - v0.x) * invD;
        if (invD < 0.0f) {
            float temp = t1;
            t1 = t2;
            t2 = temp;
        }
        minT = fmaxf(minT, fminf(t1, t2));
        maxT = fminf(maxT, fmaxf(t1, t2));
        if (minT > maxT) return false;
    }

    // Remove the sync barrier
    __syncthreads();

    for (int i = 0; i < 3; ++i) {
        float invD = 1.0f / (v1.y - v0.y);
        float t1 = (aabbMin.y - v0.y) * invD;
        float t2 = (aabbMax.y - v0.y) * invD;
        if (invD < 0.0f) {
            float temp = t1;
            t1 = t2;
            t2 = temp;
        }
        minT = fmaxf(minT, fminf(t1, t2));
        maxT = fminf(maxT, fmaxf(t1, t2));
        if (minT > maxT) return false;
    }

    for (int i = 0; i < 3; ++i) {
        float invD = 1.0f / (v1.z - v0.z);
        float t1 = (aabbMin.z - v0.z) * invD;
        float t2 = (aabbMax.z - v0.z) * invD;
        if (invD < 0.0f) {
            float temp = t1;
            t1 = t2;
            t2 = temp;
        }
        minT = fmaxf(minT, fminf(t1, t2));
        maxT = fminf(maxT, fmaxf(t1, t2));
        if (minT > maxT) return false;
    }

    return true;
}

extern "C" __global__ void kernel_entry(
    float* aabbMins, float* aabbMaxs, float* tri_v0s, float* tri_v1s, float* tri_v2s,
    int numAABBs, int numTris
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAABBs * numTris) return;

    const int aabbIdx = idx / numTris;
    const int triIdx = idx % numTris;

    float3 aabbMin = make_float3(aabbMins[aabbIdx * 3], aabbMins[aabbIdx * 3 + 1], aabbMins[aabbIdx * 3 + 2]);
    float3 aabbMax = make_float3(aabbMaxs[aabbIdx * 3], aabbMaxs[aabbIdx * 3 + 1], aabbMaxs[aabbIdx * 3 + 2]);
    float3 v0 = make_float3(tri_v0s[triIdx * 9], tri_v0s[triIdx * 9 + 1], tri_v0s[triIdx * 9 + 2]);
    float3 v1 = make_float3(tri_v1s[triIdx * 9], tri_v1s[triIdx * 9 + 1], tri_v1s[triIdx * 9 + 2]);
    float3 v2 = make_float3(tri_v2s[triIdx * 9], tri_v2s[triIdx * 9 + 1], tri_v2s[triIdx * 9 + 2]);

    bool result = intersectAABBTriangle(aabbMin, aabbMax, v0, v1, v2);
    // Write result to global memory or shared memory as needed
}
