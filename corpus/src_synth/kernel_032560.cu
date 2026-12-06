// task: Interaction map generation (int8, per-voxel atom type)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input voxel data with atom types as int8_t
// bounds: in_data is 3D array of dimensions [x_size, y_size, z_size]
// launch: 1 block per voxel, grid size equals the volume of the input data

__device__ float calculateInteraction(int8_t typeA, int8_t typeB) {
    // Example interaction function
    return (typeA == typeB) ? 1.0f : -0.5f;
}

extern "C" __global__ void kernel_entry(const int8_t* in_data, float* out_map, long long x_size, long long y_size, long long z_size) {
    long long idx = blockIdx.x + blockIdx.y * x_size + blockIdx.z * x_size * y_size;

    if (idx >= x_size * y_size * z_size) return;

    int8_t voxel_type = in_data[idx];
    float interaction_sum = 0.0f;

    // Grid-stride loop for neighboring voxels
    for (long long dx = -1; dx <= 1; ++dx) {
        for (long long dy = -1; dy <= 1; ++dy) {
            for (long long dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;

                long long nx = blockIdx.x + dx;
                long long ny = blockIdx.y + dy;
                long long nz = blockIdx.z + dz;

                if (nx < 0 || nx >= x_size || ny < 0 || ny >= y_size || nz < 0 || nz >= z_size) continue;

                __syncthreads(); // Move this sync before the read
                int8_t neighbor_type = in_data[nx + ny * x_size + nz * x_size * y_size];
                interaction_sum += calculateInteraction(voxel_type, neighbor_type);
            }
        }
    }

    out_map[idx] = interaction_sum;
}
