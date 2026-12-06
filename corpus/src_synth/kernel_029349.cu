// task: Normalize float3 vertex tangent vectors in-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* tangents, int numVertices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numVertices)) return;

    float3& tangent = tangents[idx];
    float len = tangent.x * tangent.x + tangent.y * tangent.y + tangent.z * tangent.z;
    if (len > 0.0f) {
        float invLen = rsqrt(len);
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        tangent.x *= invLen;
        tangent.y *= invLen;
        tangent.z *= invLen;
    }
}
