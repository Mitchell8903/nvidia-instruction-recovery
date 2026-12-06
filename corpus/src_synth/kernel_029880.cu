// task: Accumulate 3D voxel counts for Voronoi regions (int, atomic int add).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputVoxels: [in] pointer to the 3D grid of voxels
//        numVoxels: [in] total number of voxels in the grid
//        regions: [out] pointer to the array where region counts will be stored
// bounds: numVoxels > 0, inputVoxels and regions are valid pointers
// launch: grid-stride loop over voxels

extern "C" __global__ void kernel_entry(const int* __restrict__ inputVoxels, const int numVoxels, int* __restrict__ regions) {
    long long voxelIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (voxelIndex < numVoxels) {
        // Injected WAW race by replacing atomicAdd with a plain write
        regions[inputVoxels[voxelIndex]] = 1;
    }
}
