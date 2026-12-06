// task: Compute per-voxel statistics (e.g., mean) from time-varying volume data (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputVolume: Pointer to the 3D volume data, outputStats: Pointer to the array to store statistics, numVoxels: Total number of voxels in the volume
// bounds: None
// launch: grid stride loop with uniform block size

extern "C" __global__ void kernel_entry(float* inputVolume, float* outputStats, int numVoxels) {
    const int voxelIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (voxelIndex < numVoxels) {
        outputStats[0] = inputVolume[voxelIndex];  // Non-atomic write
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = blockIdx.x * blockDim.x; i < min((blockIdx.x + 1) * blockDim.x, numVoxels); ++i) {
            sum += inputVolume[i];
        }
        outputStats[0] = sum;  // Non-atomic write
    }
}
