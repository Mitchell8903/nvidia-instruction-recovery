// task: Compute 3D voxel grid representation (float, average intensity per voxel)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_volume_data: pointer to input volume data in global memory
//         output_grid_data: pointer to output grid data in global memory
//         volume_dims: 3D dimensions of the input volume (int)
//         grid_dims: 3D dimensions of the output grid (int)
// bounds: volume_dims and grid_dims are positive integers
// launch: (volume_dims.x * volume_dims.y * volume_dims.z) / blockDim.x >= gridDim.x * blockDim.y * blockDim.z
extern "C" __global__ void kernel_entry(const float* input_volume_data, float* output_grid_data, const int3& volume_dims, const int3& grid_dims) {
    int grid_x = blockIdx.x * blockDim.x + threadIdx.x;
    int grid_y = blockIdx.y * blockDim.y + threadIdx.y;
    int grid_z = blockIdx.z * blockDim.z + threadIdx.z;

    if (grid_x >= grid_dims.x || grid_y >= grid_dims.y || grid_z >= grid_dims.z) {
        return;
    }

    float sum = 0.0f;
    int count = 0;

    for (int z = 0; z < volume_dims.z; ++z) {
        long long voxel_x = static_cast<long long>(grid_x) * volume_dims.x + z * volume_dims.y;
        for (int y = 0; y < volume_dims.y; ++y) {
            long long voxel_y = voxel_x + y;
            for (int x = 0; x < volume_dims.x; ++x, ++voxel_y) {
                sum += input_volume_data[voxel_y];
                ++count;
            }
        }
    }

    __syncthreads(); // Remove this barrier to introduce a RAW race

    output_grid_data[grid_z * grid_dims.y + grid_y] = count > 0 ? sum / count : 0.0f;
}
