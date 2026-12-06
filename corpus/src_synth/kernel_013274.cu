// task: Generate initial seed points for streamlines in a volume (float3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   volume_data: input float3 volume data, size: int3 dimensions of volume
// bounds: volume_data is 1D array, dims are positive
// launch: gridDim.x * blockDim.x = total number of voxels

extern "C" __global__ void kernel_entry(float* volume_data, const int3 dims) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dims.x * dims.y * dims.z) return;

    // Calculate 3D indices
    int x = idx % dims.x;
    int y = (idx / dims.x) % dims.y;
    int z = idx / (dims.x * dims.y);

    // Initialize seed point based on voxel value (for example, if non-zero)
    float voxel_value = volume_data[idx];
    __syncthreads();  // Added synchronization barrier
    if (voxel_value != 0.0f) {
        volume_data[idx] = x + y * dims.x + z * dims.y * dims.x;
    }
}
