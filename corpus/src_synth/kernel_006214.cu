// task: Compute visibility factor for global illumination (float, ray marching through signed distance field)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   sdf_data: Pointer to the signed distance field data
// bounds: sdf_data is a 3D array of floats with dimensions [grid_size_x][grid_size_y][grid_size_z]
// launch: grid size must be equal to the dimensions of the SDF grid; block size can vary

extern "C" __global__ void kernel_entry(const float* sdf_data, int grid_size_x, int grid_size_y, int grid_size_z, float* visibility_factor) {
    // Grid-stride loop for each voxel in the SDF grid
    long long voxel_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (voxel_index >= grid_size_x * grid_size_y * grid_size_z) return;

    int x = voxel_index % grid_size_x;
    int y = (voxel_index / grid_size_x) % grid_size_y;
    int z = voxel_index / (grid_size_x * grid_size_y);

    // Read the signed distance at the current voxel
    float sdf_value = sdf_data[voxel_index + 1];  // Out-of-bounds read

    // Initialize visibility factor for this voxel
    visibility_factor[voxel_index] = 0.0f;

    // Check if the voxel is inside an object (sdf < 0)
    if (sdf_value < 0.0f) {
        // Calculate the visibility factor based on the distance to the surface
        float abs_sdf_value = fabs(sdf_value);
        visibility_factor[voxel_index] = exp(-abs_sdf_value * abs_sdf_value);
    }

    __syncthreads();
}
