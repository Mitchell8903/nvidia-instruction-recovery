// task: Refine 3D connected components using 26-connectivity and `atomicMin`
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   image: input 3D volume with labels, size: dimensions of the volume
// bounds: all indices are within [0, size.x*size.y*size.z)
// launch: grid-stride loop over voxels

__device__ __forceinline__
void refineComponent(char* image, int sizeX, int sizeY, int sizeZ) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(sizeX * sizeY * sizeZ)) return;

    char label = image[idx];
    if (label == 0) return; // Skip background

    bool refined = false;
    for (int dx = -1; dx <= 1 && !refined; ++dx) {
        for (int dy = -1; dy <= 1 && !refined; ++dy) {
            for (int dz = -1; dz <= 1 && !refined; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;

                long long neighborIdx = idx + dx * sizeY * sizeZ + dy * sizeZ + dz;
                if (neighborIdx < 0 || neighborIdx >= static_cast<long long>(sizeX * sizeY * sizeZ)) continue;

                char neighborLabel = image[neighborIdx];
                if (neighborLabel != label) {
                    refined = true;
                }
            }
        }
    }

    if (refined) {
        image[idx] = 0; // Non-atomic write instead of atomicMin
    }
}

extern "C" __global__ void kernel_entry(char* image, int sizeX, int sizeY, int sizeZ) {
    refineComponent(image, sizeX, sizeY, sizeZ);
}
