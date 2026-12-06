// task: Apply a perspective divide to float4 homogeneous vertices (in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float4* vertices - input/output array of homogeneous vertices
// bounds: vertices points to valid memory for numVertices * sizeof(float4)
// launch: block size must be at least 1, grid size can be any positive integer
extern "C" __global__ void kernel_entry(float4* vertices, int numVertices) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numVertices) return;

    float4& v = vertices[idx];
    float w_inv = 1.0f / v.w; // non-atomic write instead of atomicCAS
    v.x *= w_inv; // non-atomic write instead of atomicExch
    v.y *= w_inv; // non-atomic write instead of atomicAdd
    v.z *= w_inv;
    v.w = w_inv; // non-atomic write instead of atomicCAS
}
