// task: Compute electron density on a real-space grid (float, shared memory basis cache).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float computeElectronDensity(float* realSpaceGrid, int gridX, int gridY, int gridZ, int xIdx, int yIdx, int zIdx) {
    // Bounds check for shared memory access
    if (xIdx >= gridX || yIdx >= gridY || zIdx >= gridZ) return 0.0f;
    
    long long linearIndex = static_cast<long long>(xIdx) * gridY * gridZ + yIdx * gridZ + zIdx;
    return realSpaceGrid[linearIndex];
}

extern "C" __global__ void kernel_entry(float* realSpaceGrid, float* electronDensityGrid, int gridX, int gridY, int gridZ) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check for global memory access
    if (x >= gridX || y >= gridY || z >= gridZ) return;

    float density = computeElectronDensity(realSpaceGrid, gridX, gridY, gridZ, x, y, z);
    electronDensityGrid[z * gridY * gridX + y * gridX + x] = density; // WAW race here
}
