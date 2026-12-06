// task: Ray Tracing 3D voxel grid traversal for ray propagation (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   orig[3]: origin of the ray; dir[3]: direction vector of the ray; voxels[3]: dimensions of the voxel grid; max_steps: maximum number of steps the ray can take
// bounds: orig and dir must be normalized such that each component is in [-1, 1]; voxels must be positive integers; max_steps must be a non-negative integer
// launch: gridDim.x = (voxels[0] + blockDim.x - 1) / blockDim.x; gridDim.y = (voxels[1] + blockDim.y - 1) / blockDim.y; gridDim.z = (voxels[2] + blockDim.z - 1) / blockDim.z

__device__ int get_voxel_index(float x, float y, float z, const int* voxels) {
    return static_cast<int>(x * (voxels[0] - 1)) +
           static_cast<int>(y * (voxels[1] - 1)) * voxels[0] +
           static_cast<int>(z * (voxels[2] - 1)) * voxels[0] * voxels[1];
}

__device__ bool is_inside_voxel(float x, float y, float z, const int* voxels) {
    return x >= 0 && x < 1 &&
           y >= 0 && y < 1 &&
           z >= 0 && z < 1;
}

extern "C" __global__ void kernel_entry(const float* orig, const float* dir, const int* voxels, const int max_steps, int* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= voxels[0] * voxels[1] * voxels[2]) return;

    int voxel_idx = get_voxel_index(orig[0] + static_cast<float>(idx) * dir[0],
                                     orig[1] + static_cast<float>(idx) * dir[1],
                                     orig[2] + static_cast<float>(idx) * dir[2], voxels);

    if (voxel_idx < 0 || voxel_idx >= voxels[0] * voxels[1] * voxels[2]) return;

    output[idx] = is_inside_voxel(orig[0] + static_cast<float>(idx) * dir[0],
                                   orig[1] + static_cast<float>(idx) * dir[1],
                                   orig[2] + static_cast<float>(idx) * dir[2], voxels);
}
