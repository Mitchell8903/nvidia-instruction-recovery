// task: Compute new vertex positions for barycentric subdivision (float3)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vertices: input vertex positions, 3D float vectors
// bounds: vertices must be allocated with at least n+1 vertices for n triangles
// launch: (n+1) * 32 threads per block, at least ceil((n+1)/32) blocks

__device__ __forceinline__
float3 interpolate(float3 a, float3 b, float t) {
    return make_float3(a.x + t*(b.x - a.x), a.y + t*(b.y - a.y), a.z + t*(b.z - a.z));
}

extern "C" __global__ void kernel_entry(float3* vertices, const int n) {
    const int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index >= n + 1) return;

    float3 v0 = vertices[index * 3];
    float3 v1 = vertices[index * 3 + 1];
    float3 v2 = vertices[index * 3 + 2];

    vertices[index * 3] = interpolate(v0, v1, 0.5f);
    vertices[index * 3 + 1] = interpolate(v1, v2, 0.5f);
    vertices[index * 3 + 2] = interpolate(v2, v0, 0.5f);

    __syncthreads();

    // Inject oob_write vulnerability
    if (index < n) {
        vertices[index * 3 + 3] = make_float3(0, 0, 0); // Out-of-bounds write
    }
}
