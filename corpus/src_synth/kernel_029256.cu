// task: Generate a 2D elevation map from 3D point cloud (float3 to float, atomicMin Z per XY cell)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - pointer to device array of float3 points
//         numPoints - number of points in the input array
//         width - width of the output 2D elevation map (X dimension)
//         height - height of the output 2D elevation map (Y dimension)
//         elevationMap - pointer to device array where the elevation map will be stored
// bounds: numPoints > 0, width > 0, height > 0, points and elevationMap are valid pointers
// launch: at least one block, threads per block >= 1

__device__ float getMinZ(float3 point) {
    return point.z;
}

extern "C" __global__ void kernel_entry(const float3* points, int numPoints, int width, int height, float* elevationMap) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;
    float minZ = getMinZ(points[0]);

    for (int i = 1; i < numPoints; ++i) {
        float z = getMinZ(points[i]);
        if (z < minZ) minZ = z;
    }

    elevationMap[index] = minZ; // Race condition here
}
