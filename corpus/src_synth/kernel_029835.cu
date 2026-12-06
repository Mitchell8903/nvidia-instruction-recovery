// task: Identify nearest 3D site using float Manhattan distance for a voxel.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* sites, float* target, int num_sites, float* distances, int* indices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_sites) return;

    float target_x = target[0];
    float target_y = target[1];
    float target_z = target[2];

    float min_distance = __FLT_MAX__;
    int min_index = -1;

    for (int i = 0; i < num_sites; ++i) {
        float site_x = sites[i * 3 + 0];
        float site_y = sites[i * 3 + 1];
        float site_z = sites[i * 3 + 2];

        float distance = fabs(site_x - target_x) + fabs(site_y - target_y) + fabs(site_z - target_z);

        if (distance < min_distance) {
            min_distance = distance;
            min_index = i;
        }
    }

    indices[idx] = min_index; // Remove __syncthreads() here
    distances[idx] = min_distance; // Swap the order of read and write
}
