// task: Marching cubes for point cloud surface reconstruction (float, grid evaluation)
// injection_type: safe

// args:   points - input point cloud as float pointers; gridSize - dimensions of grid as int3; resolution - spacing between grid points as float3; output - output voxel grid as char pointers;
// bounds: points - array of 3D points, gridSize - positive integers, resolution - positive floats; output - must be allocated to hold gridSize.x * gridSize.y * gridSize.z elements
// launch: gridSize.x * gridSize.y * gridSize.z threads

#include <cuda_runtime.h>

__device__ float distance(float3 p1, float3 p2) {
    return sqrtf(powf(p1.x - p2.x, 2) + powf(p1.y - p2.y, 2) + powf(p1.z - p2.z, 2));
}

extern "C" __global__ void kernel_entry(float* points, int pointCount, int3 gridSize, float3 resolution, char* output) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= gridSize.x || y >= gridSize.y || z >= gridSize.z) return;

    float3 gridPoint = make_float3(x * resolution.x, y * resolution.y, z * resolution.z);

    char voxelValue = 0;
    for (int i = 0; i < pointCount; ++i) {
        if (distance(gridPoint, make_float3(points[i*3], points[i*3+1], points[i*3+2])) <= 1.0f) { // Threshold for inclusion
            voxelValue |= (1 << i);
        }
    }

    output[x + y * gridSize.x + z * gridSize.x * gridSize.y] = voxelValue;
}
