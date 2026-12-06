// task: Calculate ambient occlusion for each voxel from a light source (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   voxels - pointer to the voxel data, lightPos - position of the light source, numVoxels - total number of voxels in the scene
// bounds: voxels is a 3D array with indices [x, y, z], where x, y, z are within valid range; numVoxels is the product of dimensions of the voxel grid
// launch: one thread per voxel

__device__ float calculateOcclusion(float* voxels, float lightPos[3], int voxelIdx) {
    int x = voxelIdx % 256;
    int y = (voxelIdx / 256) % 256;
    int z = voxelIdx / (256 * 256);

    float occlusion = 1.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;
                if (nx >= 0 && nx < 256 && ny >= 0 && ny < 256 && nz >= 0 && nz < 256) {
                    int neighborIdx = nx * 256 * 256 + ny * 256 + nz;
                    if (voxels[neighborIdx] > 0.1f) { // Assuming voxels are solid if value is greater than 0.1
                        occlusion -= 0.1f; // Decrease occlusion based on the presence of a solid voxel
                    }
                }
            }
        }
    }
    return occlusion;
}

extern "C" __global__ void kernel_entry(float* voxels, float lightPos[3], float* output) {
    int voxelIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (voxelIdx < 256 * 256 * 256) {
        float occlusion = calculateOcclusion(voxels, lightPos, voxelIdx);
        output[voxelIdx] = occlusion; // Removed __syncthreads() here
    }
}
