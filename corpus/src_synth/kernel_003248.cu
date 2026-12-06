// task: Reorder rays spatially using Morton codes (uint, sort)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rays: input rays to reorder, mortonCodes: output morton codes, numRays: number of rays to reorder
// bounds: numRays > 0
// launch: grid stride, no shared memory, no conditionals

__device__ uint morton3D(int x, int y, int z) {
    x = (x | (x << 1)) & 0x55555555;
    x = (x | (x << 2)) & 0x33333333;
    x = (x | (x << 4)) & 0x0F0F0F0F;
    x = (x | (x << 8)) & 0x00FF00FF;
    x = (x | (x << 16)) & 0x0000FFFF;

    y = (y | (y << 1)) & 0x55555555;
    y = (y | (y << 2)) & 0x33333333;
    y = (y | (y << 4)) & 0x0F0F0F0F;
    y = (y | (y << 8)) & 0x00FF00FF;
    y = (y | (y << 16)) & 0x0000FFFF;

    z = (z | (z << 1)) & 0x55555555;
    z = (z | (z << 2)) & 0x33333333;
    z = (z | (z << 4)) & 0x0F0F0F0F;
    z = (z | (z << 8)) & 0x00FF00FF;
    z = (z | (z << 16)) & 0x0000FFFF;

    return ((unsigned long)z << 24) + ((unsigned long)y << 12) + x;
}

extern "C" __global__ void kernel_entry(const int* rays, uint* mortonCodes, const int numRays) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numRays) {
        int rayX = rays[idx * 3 + 0];
        int rayY = rays[idx * 3 + 1];
        int rayZ = rays[idx * 3 + 2];

        mortonCodes[idx] = morton3D(rayX, rayY, rayZ);
    }
}
