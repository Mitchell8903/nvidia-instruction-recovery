// task: Compute the surface normal vectors for an immersed boundary (float3)
// injection_type: safe

// args:   float3* positions, float3* normals, int numVertices, float* tangents, int stride
// bounds: positions, normals, tangents are valid pointers; numVertices is non-negative
// launch: grid-stride loop over vertices

#include <cuda_runtime.h>

__device__ float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y,
                       a.z * b.x - a.x * b.z,
                       a.x * b.y - a.y * b.x);
}

extern "C" __global__ void kernel_entry(float3* positions, float3* normals, int numVertices, float* tangents, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numVertices) {
        float3 p0 = positions[idx];
        float3 t0 = make_float3(tangents[idx * stride], tangents[idx * stride + 1], tangents[idx * stride + 2]);

        float3 n0 = cross(p0, t0);
        normals[idx] = n0;
    }
}
