// task: Voxelization of complex geometry for FDTD domain (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* voxelizedData,  // [out] voxelized data array
    float* vertexPositions,  // [in] vertex positions array
    int numVertices,  // [in] number of vertices
    int gridWidth,  // [in] width of the FDTD grid
    int gridHeight,  // [in] height of the FDTD grid
    int gridDepth,  // [in] depth of the FDTD grid
    float voxelSize  // [in] size of each voxel
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numVertices) return;

    const float3 vertex = {vertexPositions[idx * 3], vertexPositions[idx * 3 + 1], vertexPositions[idx * 3 + 2]};
    const int3 voxelIndices = {
        static_cast<int>((vertex.x / voxelSize) + 0.5f),
        static_cast<int>((vertex.y / voxelSize) + 0.5f),
        static_cast<int>((vertex.z / voxelSize) + 0.5f)
    };

    if (voxelIndices.x < 0 || voxelIndices.x >= gridWidth ||
        voxelIndices.y < 0 || voxelIndices.y >= gridHeight ||
        voxelIndices.z < 0 || voxelIndices.z >= gridDepth) {
        return;
    }

    const int voxelIndex = voxelIndices.x + voxelIndices.y * gridWidth + voxelIndices.z * gridWidth * gridHeight;
    atomicAdd(&voxelizedData[voxelIndex], 1);  // Removed __syncthreads()
}
