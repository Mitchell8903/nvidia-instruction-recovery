// task: Compute a 3D texture atlas from multiple smaller volumes (uchar4)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   volumeData - pointer to array of small volumes
//         numVolumes - number of small volumes
//         volSizeX, volSizeY, volSizeZ - dimensions of each small volume
//         atlasWidth, atlasHeight, atlasDepth - dimensions of the output atlas
//         atlasData - pointer to the output atlas data
// bounds: numVolumes > 0, volSizeX, volSizeY, volSizeZ > 0, atlasWidth, atlasHeight, atlasDepth > 0
// launch: 1D block grid to cover the entire atlas, with blockDim.x * blockDim.y * blockDim.z >= atlasWidth * atlasHeight * atlasDepth

extern "C" __global__ void kernel_entry(
    const uchar4* volumeData,
    int numVolumes,
    int volSizeX,
    int volSizeY,
    int volSizeZ,
    int atlasWidth,
    int atlasHeight,
    int atlasDepth,
    uchar4* atlasData
) {
    long long atlasIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atlasIdx >= atlasWidth * atlasHeight * atlasDepth) return;

    int x = atlasIdx % atlasWidth;
    int y = (atlasIdx / atlasWidth) % atlasHeight;
    int z = atlasIdx / (atlasWidth * atlasHeight);

    int volX = x / volSizeX;
    int volY = y / volSizeY;
    int volZ = z / volSizeZ;

    int localX = x - volX * volSizeX;
    int localY = y - volY * volSizeY;
    int localZ = z - volZ * volSizeZ;

    int volumeIdx = volZ * numVolumes * volSizeX * volSizeY + volY * numVolumes * volSizeX + volX * numVolumes;

    if (volX < numVolumes && volY < numVolumes && volZ < numVolumes) {
        atlasData[atlasIdx] = volumeData[volumeIdx + localZ * volSizeX * volSizeY + localY * volSizeX + localX];
    } else {
        atlasData[atlasIdx + 1] = make_uchar4(0, 0, 0, 255); // Fill with transparent white if out of bounds
    }
}
