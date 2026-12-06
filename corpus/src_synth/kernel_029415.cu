// task: Compute average positions for Catmull-Clark subdivision new face vertices (float3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   old_positions - pointer to array of float3s, num_vertices - int, old_face_indices - pointer to array of uint2s, num_faces - int, new_positions - output pointer for float3s
// bounds: num_vertices >= 0, num_faces >= 0, old_positions[num_vertices] is valid, old_face_indices[num_faces] is valid
// launch: at least one block with at least one thread, grid stride loop over faces

__device__ float3 average(float3 a, float3 b) {
    return make_float3((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f, (a.z + b.z) * 0.5f);
}

extern "C" __global__ void kernel_entry(float3* old_positions, int num_vertices, uint2* old_face_indices, int num_faces, float3* new_positions) {
    unsigned int face_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (face_index >= num_faces) return;

    uint2 indices = old_face_indices[face_index];
    float3 pos1 = old_positions[indices.x];
    float3 pos2 = old_positions[indices.y];

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    new_positions[face_index] = average(pos1, pos2);
}
