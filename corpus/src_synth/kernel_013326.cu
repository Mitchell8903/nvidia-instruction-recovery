// task: Render cylinders by expanding vertices (float3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: input float3* to vertex positions
// bounds: vertices points to a valid array of at least count elements
// launch: at least one block, each thread processes one vertex

__device__ float3 expand_vertex(float3 v) {
    // Example expansion logic: scale vertex by 2.0
    return make_float3(v.x * 2.0f, v.y * 2.0f, v.z * 2.0f);
}

extern "C" __global__ void kernel_entry(float3* vertices, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= count) { // Vulnerability: out-of-bounds read
        vertices[idx] = expand_vertex(vertices[idx]);
    }
}
