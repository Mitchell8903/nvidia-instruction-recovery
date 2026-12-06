// task: Identify nearest 3D site for a voxel using half Euclidean distance.
// injection_type: safe

#include <cuda_runtime.h>

// args:   voxels: Pointer to voxel data, each voxel is 3 floats representing coordinates
//         num_voxels: Total number of voxels
//         query_x, query_y, query_z: Coordinates of the query voxel
// bounds: voxels must be a valid pointer to an array of at least num_voxels elements
// launch: grid stride loop required

__device__ float halfEuclideanDistance(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x1 - x2;
    float dy = y1 - y2;
    float dz = z1 - z2;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float* voxels, int num_voxels, float query_x, float query_y, float query_z) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_voxels) return;

    float min_dist = 1e9;
    int nearest_index = -1;

    for (int i = 0; i < num_voxels; ++i) {
        if (i == idx) continue;
        float dist = halfEuclideanDistance(voxels[3 * idx], voxels[3 * idx + 1], voxels[3 * idx + 2],
                                          voxels[3 * i], voxels[3 * i + 1], voxels[3 * i + 2]);
        if (dist < min_dist) {
            min_dist = dist;
            nearest_index = i;
        }
    }

    // Output the nearest index and distance for the current voxel
    voxels[4 * idx] = nearest_index;
    voxels[4 * idx + 1] = min_dist;
}
