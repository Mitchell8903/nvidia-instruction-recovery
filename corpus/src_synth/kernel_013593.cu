// task: CT forward projection, float, ray tracing through Hounsfield units
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* hounsfield_units,
    const char* projection_matrix,
    float* output_projection,
    int width, int height, int depth,
    int num_projections) {

    // args:   hounsfield_units - input Hounsfield units volume
    //         projection_matrix - 4x4 projection matrix for each projection
    //         output_projection - output projection data
    // bounds: width > 0, height > 0, depth > 0, num_projections > 0
    // launch: one block per projection with threads corresponding to voxels

    int proj_idx = blockIdx.x;
    if (proj_idx >= num_projections) return;

    const float* hounsfield_row = &hounsfield_units[depth * height * proj_idx];
    const char* matrix_row = &projection_matrix[16 * proj_idx];

    float output_value = 0.0f;
    int voxel_x, voxel_y, voxel_z;

    for (voxel_z = 0; voxel_z < depth; ++voxel_z) {
        for (voxel_y = 0; voxel_y < height; ++voxel_y) {
            for (voxel_x = 0; voxel_x < width; ++voxel_x) {
                long long idx = voxel_z * height * width + voxel_y * width + voxel_x;
                if (idx >= depth * height * width) continue;

                float ray_x = matrix_row[12] * voxel_x + matrix_row[13] * voxel_y + matrix_row[14] * voxel_z + matrix_row[15];
                float ray_y = matrix_row[8] * voxel_x + matrix_row[9] * voxel_y + matrix_row[10] * voxel_z + matrix_row[11];
                float ray_z = matrix_row[4] * voxel_x + matrix_row[5] * voxel_y + matrix_row[6] * voxel_z + matrix_row[7];

                if (ray_x != 0.0f && ray_y != 0.0f && ray_z != 0.0f) {
                    output_value += hounsfield_row[idx]; // OOB write here
                }
            }
        }
    }

    atomicAdd(&output_projection[proj_idx], output_value);
}
