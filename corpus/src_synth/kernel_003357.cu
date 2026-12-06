// task: Apply temporal smoothing to voxelized GI (float3, history buffer, 3D texture)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define VoxelType float3

__device__ VoxelType smoothVoxel(VoxelType current, VoxelType prev, float alpha) {
    return make_float3(
        (1 - alpha) * current.x + alpha * prev.x,
        (1 - alpha) * current.y + alpha * prev.y,
        (1 - alpha) * current.z + alpha * prev.z
    );
}

extern "C" __global__ void kernel_entry(VoxelType* output, const VoxelType* input, const VoxelType* history, float alpha, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    output[z * width * height + y * width + x] = smoothVoxel(input[z * width * height + y * width + x], history[z * width * height + y * width + x], alpha);
}
