// task: Point cloud voxel grid downsampling (float points, average coordinates)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - input point cloud, n - number of points, gridSize - dimensions of the voxel grid
// bounds: points is a valid pointer, n > 0, gridSize[i] > 0 for i = 0 to 2
// launch: gridDim.x * blockDim.x >= n / (gridSize.x * gridSize.y * gridSize.z)

extern "C" __global__ void kernel_entry(float* points, float* output, int n, int* voxelIndices, const int* gridSize) {
    long long linearIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (linearIndex >= n) return;

    float x = points[linearIndex * 3];
    float y = points[linearIndex * 3 + 1];
    float z = points[linearIndex * 3 + 2];

    int voxelX = static_cast<int>(x / gridSize[0]);
    int voxelY = static_cast<int>(y / gridSize[1]);
    int voxelZ = static_cast<int>(z / gridSize[2]);

    long long voxelLinearIndex = voxelX * (gridSize[1] * gridSize[2]) + voxelY * gridSize[2] + voxelZ;

    // Missing __syncthreads() here
    output[voxelLinearIndex * 3] += x;
    output[voxelLinearIndex * 3 + 1] += y;
    output[voxelLinearIndex * 3 + 2] += z;

    atomicAdd(&voxelIndices[voxelLinearIndex], 1);
}
