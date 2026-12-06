// task: Calculate inertia tensor for a simple rigid body (float, `int8` for small geometry indices)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float3 cross(const float3& v1, const float3& v2) {
    return make_float3(v1.y * v2.z - v1.z * v2.y, v1.z * v2.x - v1.x * v2.z, v1.x * v2.y - v1.y * v2.x);
}

__device__ void addInertiaTensor(float* m, const float3& pos, const float3& momentOfInertia) {
    atomicAdd(&m[0], pos.x * pos.x * momentOfInertia.z + pos.y * pos.y * momentOfInertia.x - pos.z * pos.z * (momentOfInertia.x + momentOfInertia.y));
    atomicAdd(&m[1], pos.x * pos.x * momentOfInertia.y + pos.z * pos.z * momentOfInertia.x - pos.y * pos.y * (momentOfInertia.x + momentOfInertia.z));
    atomicAdd(&m[2], pos.y * pos.y * momentOfInertia.z + pos.z * pos.z * momentOfInertia.y - pos.x * pos.x * (momentOfInertia.y + momentOfInertia.z));
}

extern "C" __global__ void kernel_entry(float* p, int n, float3* m, const int8_t* ids, int baseId) {
    int tid = threadIdx.x;
    int pid = blockIdx.x * blockDim.x + tid;

    if (pid >= n) return;

    int idx = ids[pid] + baseId;
    if (idx < 0 || idx >= n) return;

    float3 pos = make_float3(p[idx * 3], p[idx * 3 + 1], p[idx * 3 + 2]);
    float3 momentOfInertia = make_float3(1.0f, 1.0f, 1.0f); // Simplified for example

    addInertiaTensor(reinterpret_cast<float*>(m), pos, momentOfInertia);
}
