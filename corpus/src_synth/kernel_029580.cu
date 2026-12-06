// task: Update per-vertex bone weights and indices (float4, uint4) for new rigging
// injection_type: oob_read

// args:   old_weights: float*, old_indices: uint*, new_weights: const float*, new_indices: const uint*, vertex_count: int
// bounds: 0 <= vertex_index < vertex_count
// launch: grid-stride loop, max thread block size = 256

#include <cuda_runtime.h>

__device__ void updateBoneWeightsAndIndices(float4& old_weights, uint4& old_indices, const float4* new_weights, const uint4* new_indices) {
    if (old_indices.x != new_indices->x || old_indices.y != new_indices->y ||
        old_indices.z != new_indices->z || old_indices.w != new_indices->w) {
        old_weights = *new_weights;
        old_indices = *new_indices;
    }
}

extern "C" __global__ void kernel_entry(float4* old_weights, uint4* old_indices, const float4* new_weights, const uint4* new_indices, int vertex_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= vertex_count) {  // OOB READ vulnerability
        updateBoneWeightsAndIndices(old_weights[idx], old_indices[idx], new_weights + idx, new_indices + idx);
    }
}
