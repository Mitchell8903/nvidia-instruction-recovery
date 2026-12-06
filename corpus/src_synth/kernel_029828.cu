// task: Store nearest 3D site ID and distance for a voxel using float Euclidean distance.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* voxels, int* site_ids, float* distances, int num_voxels, int num_sites) {
    const long long voxel_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (voxel_idx >= num_voxels) return;

    float min_distance = 1e9f; // Initialize to a large value
    int nearest_site_id = -1;

    for (int site_idx = 0; site_idx < num_sites; ++site_idx) {
        const long long site_offset = site_idx * 3;
        const float dx = voxels[voxel_idx * 3] - site_ids[site_offset];
        const float dy = voxels[voxel_idx * 3 + 1] - site_ids[site_offset + 1];
        const float dz = voxels[voxel_idx * 3 + 2] - site_ids[site_offset + 2];
        const float distance_squared = dx * dx + dy * dy + dz * dz;

        if (distance_squared < min_distance) {
            min_distance = distance_squared;
            nearest_site_id = site_idx;
        }
    }

    distances[voxel_idx] = min_distance;
    // Introduce OOB write
    site_ids[voxel_idx + 1] = nearest_site_id; // Shifted by +1
}
