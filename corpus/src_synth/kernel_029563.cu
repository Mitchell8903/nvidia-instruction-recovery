// task: Compute per-vertex blend shape target deltas (float3)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vertexCount: number of vertices, float3* vertices: input vertex positions, float4* targets: input blend shape targets, float3* output: output vertex deltas
// bounds: vertexCount >= 0, vertices and targets are valid pointers to at least vertexCount elements, output is a valid pointer
// launch: grid stride loop required

__device__ void safeAdd(float3& a, const float3& b) {
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
}

extern "C" __global__ void kernel_entry(int vertexCount, float3* vertices, float4* targets, float3* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= vertexCount) return;

    // Ensure bounds checking
    const float3& vertex = vertices[idx];
    const float4& target = targets[idx];

    // Initialize output to zero
    output[idx] = make_float3(0.0f, 0.0f, 0.0f);

    // Compute the delta (target - vertex)
    safeAdd(output[idx], make_float3(target.x, target.y, target.z));
    safeAdd(output[idx], make_float3(-vertex.x, -vertex.y, -vertex.z));

    __syncthreads();
}
