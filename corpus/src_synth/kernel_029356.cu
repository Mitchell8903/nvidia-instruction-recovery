// task: Compute integer grid coordinates (int3) for float3 vertices
// injection_type: safe

#include <cuda_runtime.h>

// args:   positions - input float3 array of vertex positions
// bounds: positions is a valid pointer to at least numVertices elements
// launch: numVertices must be positive, grid and block sizes are arbitrary

__device__ __forceinline__ int3 float3ToInt3(float3 pos) {
    return make_int3(
        static_cast<int>(pos.x),
        static_cast<int>(pos.y),
        static_cast<int>(pos.z)
    );
}

extern "C" __global__ void kernel_entry(const float3* positions, int numVertices, int3* outIndices) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numVertices) return;

    outIndices[idx] = float3ToInt3(positions[idx]);
}
