// task: Compute spatial median of primitive centroids for KD-tree split (float3 centroids, float split_plane_pos).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   centroids: input array of float3 centroids, split_plane_pos: position of the split plane as a float
// bounds: centroids is at least as large as block size, split_plane_pos is a single float value
// launch: grid stride loop with block size equal to or less than centroid count

extern "C" __global__ void kernel_entry(float3* centroids, float split_plane_pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= blockDim.x * gridDim.x) return;

    if (centroids[idx].x < split_plane_pos) {
        centroids[idx + 1].z += 1.0f; // Out-of-bounds write: write to the next element
    }
}
