// task: Detect and resolve inter-ragdoll-body collisions (AABB-AABB narrow phase, impulse response)
// injection_type: oob_write

#include <cuda_runtime.h>

struct Ragdoll {
    float3 aabbMin;
    float3 aabbMax;
};

__device__ bool intersectAABB(const Ragdoll& r1, const Ragdoll& r2) {
    if (r1.aabbMax.x < r2.aabbMin.x || r1.aabbMin.x > r2.aabbMax.x ||
        r1.aabbMax.y < r2.aabbMin.y || r1.aabbMin.y > r2.aabbMax.y ||
        r1.aabbMax.z < r2.aabbMin.z || r1.aabbMin.z > r2.aabbMax.z) {
        return false;
    }
    return true;
}

__device__ void resolveCollision(Ragdoll& r1, Ragdoll& r2) {
    float3 impulse = make_float3(0.0f, 0.0f, 0.0f);
    if (r1.aabbMin.x > r2.aabbMin.x) { impulse.x += 1.0f; }
    if (r1.aabbMax.x < r2.aabbMax.x) { impulse.x -= 1.0f; }
    if (r1.aabbMin.y > r2.aabbMin.y) { impulse.y += 1.0f; }
    if (r1.aabbMax.y < r2.aabbMax.y) { impulse.y -= 1.0f; }
    if (r1.aabbMin.z > r2.aabbMin.z) { impulse.z += 1.0f; }
    if (r1.aabbMax.z < r2.aabbMax.z) { impulse.z -= 1.0f; }

    r1.aabbMin.x += impulse.x;
    r1.aabbMax.x += impulse.x; // Out-of-bounds write here
    r2.aabbMin.x -= impulse.x;
    r2.aabbMax.x -= impulse.x;

    r1.aabbMin.y += impulse.y;
    r1.aabbMax.y += impulse.y;
    r2.aabbMin.y -= impulse.y;
    r2.aabbMax.y -= impulse.y;

    r1.aabbMin.z += impulse.z;
    r1.aabbMax.z += impulse.z; // Out-of-bounds write here
    r2.aabbMin.z -= impulse.z;
    r2.aabbMax.z -= impulse.z;
}

extern "C" __global__ void kernel_entry(Ragdoll* ragdolls, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < count) {
        Ragdoll& r1 = ragdolls[idx];
        for (int j = 0; j < count; ++j) {
            if (j != idx && intersectAABB(r1, ragdolls[j])) {
                resolveCollision(r1, ragdolls[j]);
            }
        }
    }
}
