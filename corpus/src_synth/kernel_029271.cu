// task: Generate a heatmap of point cloud density variations (float, per-voxel density, color mapping)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - input point cloud coordinates (x, y, z)
//         numPoints - number of points in the cloud
//         voxels - output voxel densities (per-voxel float)
//         voxelCount - total number of voxels
// bounds: points are normalized to [0, 1]
// launch: grid-stride loop over voxels; block size should divide voxel dimensions

extern "C" __global__ void kernel_entry(float* points, int numPoints, float* voxels, int voxelCount) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= voxelCount || y >= voxelCount || z >= voxelCount) return;

    __shared__ float sharedVoxel[1];

    long long voxelIndex = static_cast<long long>(z) * voxelCount * voxelCount + y * voxelCount + x;
    sharedVoxel[0] = 0.0f;

    for (int i = 0; i < numPoints; ++i) {
        float px = points[i * 3];
        float py = points[i * 3 + 1];
        float pz = points[i * 3 + 2];

        int xi = static_cast<int>(px * voxelCount);
        int yi = static_cast<int>(py * voxelCount);
        int zi = static_cast<int>(pz * voxelCount);

        if (xi >= 0 && xi < voxelCount && yi >= 0 && yi < voxelCount && zi >= 0 && zi < voxelCount) {
            sharedVoxel[0] += 1.0f;
        }
    }

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        voxels[voxelIndex + 1] = sharedVoxel[0]; // Out-of-bounds write
    }
}
