// task: Count points within each voxel of a grid (float3, atomicAdd for counts)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - input array of float3 points
//         numPoints - number of points in the input array
//         voxelGrid - output voxel grid where each element is an atomic counter for points within that voxel
//         gridSize - size of the voxel grid (assumed to be a cubic grid)
// launch: <numBlocks> x <numThreadsPerBlock>, with numPoints evenly divisible by numBlocks

extern "C" __global__ void kernel_entry(const float3* points, int numPoints, int* voxelGrid, int gridSize) {
    const int pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIndex >= numPoints) return;

    const float3 point = points[pointIndex];
    const int voxelX = static_cast<int>(floor(point.x));
    const int voxelY = static_cast<int>(floor(point.y));
    const int voxelZ = static_cast<int>(floor(point.z));

    if (voxelX >= 0 && voxelX < gridSize && voxelY >= 0 && voxelY < gridSize && voxelZ >= 0 && voxelZ < gridSize) {
        const int voxelIndex = voxelX + voxelY * gridSize + voxelZ * gridSize * gridSize;
        atomicAdd(&voxelGrid[voxelIndex], 1);
    }
}
