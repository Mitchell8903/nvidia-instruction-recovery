// task: Fill sparse voxel grid with binary occupancy (int3 coordinates, atomicCAS)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void setOccupancy(int* grid, const int3& coord) {
    long long idx = static_cast<long long>(coord.x) * gridDim.y * blockDim.z +
                   static_cast<long long>(coord.y) * blockDim.z + coord.z;
    if (idx >= 0 && idx < gridDim.x * gridDim.y * gridDim.z) {
        // Inject WAW race: Remove the atomicCAS and replace with a non-atomic write
        grid[idx] = 1; // Non-atomic write instead of atomicCAS
    }
}

extern "C" __global__ void kernel_entry(const int3* coords, int* grid, int numCoords) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < numCoords; i += blockDim.x * gridDim.x) {
        setOccupancy(grid, coords[i]);
    }
}
