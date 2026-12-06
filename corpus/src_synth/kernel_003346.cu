// task: Compute ambient occlusion from voxel data (float, cone tracing, occlusion factor)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   voxel_data (float pointer, read-only), 
//         occlusion_factor (float pointer, write-only), 
//         num_voxels (int, grid-stride loop upper bound)
// bounds: voxel_data points to a valid array of num_voxels floats
// launch: 1D block, 1D grid with at least num_voxels threads

extern "C" __global__ void kernel_entry(float* voxel_data, float* occlusion_factor, int num_voxels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the if (idx < num_voxels) guard to cause multiple threads to write
    occlusion_factor[idx] = 1.0f; // Write a constant value for simplicity
}
