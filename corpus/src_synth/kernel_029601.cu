// task: Compute per-vertex displacement map from two meshes (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   v0: Pointer to first mesh vertices (float3), v1: Pointer to second mesh vertices (float3), out: Pointer to output displacement map (float3)
// bounds: Both v0 and v1 must be accessible for the entire grid size. The output array must have at least as many elements as the input arrays.
// launch: Grid stride loop, each thread processes one vertex.

__device__ float3 sub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

extern "C" __global__ void kernel_entry(const float3* v0, const float3* v1, float3* out, int numVertices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numVertices) {
        // Remove the sync to introduce a RAW race
        // __syncthreads();
        out[idx] = sub(v0[idx], v1[idx]);
    }
}
