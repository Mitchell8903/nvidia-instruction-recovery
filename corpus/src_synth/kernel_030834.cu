// task: Sound power calculation for a monopole source (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   srcPos - position of the monopole source (float3)
//         gridOrigin - origin of the grid (float3)
//         gridSpacing - spacing between grid points in each dimension (float3)
//         gridSize - number of points in each dimension of the grid (int3)
// bounds: srcPos must be within the simulation domain
// launch: 1D grid, block size of any positive integer

extern "C" __global__ void kernel_entry(float* soundPowerGrid, float3 srcPos, float3 gridOrigin, float3 gridSpacing, int3 gridSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridSize.x * gridSize.y * gridSize.z) return;

    // Convert linear index to 3D coordinates
    int x = idx % gridSize.x;
    int y = (idx / gridSize.x) % gridSize.y;
    int z = idx / (gridSize.x * gridSize.y);

    float3 gridPoint = {gridOrigin.x + x * gridSpacing.x, 
                        gridOrigin.y + y * gridSpacing.y, 
                        gridOrigin.z + z * gridSpacing.z};

    // Calculate the distance from the source to the current grid point
    float dx = gridPoint.x - srcPos.x;
    float dy = gridPoint.y - srcPos.y;
    float dz = gridPoint.z - srcPos.z;
    float dist = sqrt(dx * dx + dy * dy + dz * dz);

    // Calculate sound power based on distance (inverse square law)
    if (dist > 0.0f) {
        float soundPower = 1.0f / (4.0f * M_PI * dist * dist);
        if (threadIdx.x < 32) { __syncthreads(); } // Injected barrier-divergence bug
        atomicAdd(&soundPowerGrid[idx], soundPower);
    }
}
