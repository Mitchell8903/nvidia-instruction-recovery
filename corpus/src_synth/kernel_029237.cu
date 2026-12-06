// task: Compute the average color of points within each voxel (uchar3, atomicAdd for sum, atomicAdd for count)
// injection_type: war_data_race

#include <cuda_runtime.h>

struct Voxel {
    float r;
    float g;
    float b;
};

__device__ void addColor(Voxel &v, uchar3 color) {
    atomicAdd(&v.r, static_cast<float>(color.x));
    atomicAdd(&v.g, static_cast<float>(color.y));
    atomicAdd(&v.b, static_cast<float>(color.z));
}

__device__ void incrementCount(int *count) {
    atomicAdd(count, 1);
}

extern "C" __global__ void kernel_entry(uchar3* points, int* pointIndices, Voxel* voxelColors, int* voxelCounts, int numPoints, int numVoxels, float voxelSize, float invVoxelSize, int* voxelIndices) {
    int voxelId = blockIdx.x * blockDim.x + threadIdx.x;
    if (voxelId >= numVoxels) return;

    Voxel v = {0.0f, 0.0f, 0.0f};
    int count = 0;

    for (int i = 0; i < numPoints; ++i) {
        int index = pointIndices[i];
        if (index >= 0 && index < numVoxels) {
            float x = points[index].x * invVoxelSize;
            float y = points[index].y * invVoxelSize;
            float z = points[index].z * invVoxelSize;

            int voxelIndex = static_cast<int>(x) + static_cast<int>(y) * numVoxels + static_cast<int>(z) * numVoxels * numVoxels;
            if (voxelIndex == voxelId) {
                addColor(v, points[index]);
                incrementCount(&count);
            }
        }
    }

    // Remove __syncthreads() to introduce WAR data race
    // __syncthreads();

    voxelColors[voxelId] = v;
    voxelCounts[voxelId] = count;
}
