// task: JFA initialization: mark site voxels with float coordinates and int ID (3D).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_coords: array of float representing X coordinates
//         y_coords: array of float representing Y coordinates
//         z_coords: array of float representing Z coordinates
//         ids:      array of int representing IDs to assign to voxels
//         grid_dim: dimensions of the 3D grid (x, y, z)
// bounds: x_coords, y_coords, z_coords have length equal to the product of grid dimensions
// launch: 1 block per voxel, linearized grid

__device__ float get_distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
}

extern "C" __global__ void kernel_entry(float* x_coords, float* y_coords, float* z_coords, int* ids, dim3 grid_dim) {
    long long voxel_idx = blockIdx.x;
    if (voxel_idx >= grid_dim.x * grid_dim.y * grid_dim.z) return;

    float target_x = x_coords[voxel_idx];
    float target_y = y_coords[voxel_idx];
    float target_z = z_coords[voxel_idx];

    int nearest_id = -1;
    float min_distance = __FLT_MAX__;

    for (long long id_idx = 0; id_idx < grid_dim.x * grid_dim.y * grid_dim.z; ++id_idx) {
        if (id_idx == voxel_idx) continue;

        float x = x_coords[id_idx];
        float y = y_coords[id_idx];
        float z = z_coords[id_idx];

        float distance = get_distance(target_x, target_y, target_z, x, y, z);
        if (distance < min_distance) {
            nearest_id = ids[id_idx]; // Removed __syncthreads() here
            min_distance = distance;
        }
    }

    ids[voxel_idx] = nearest_id;
}
