// task: Compute forces for a particle using a precomputed force field (float, trilinear interpolation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - position of the particle (x, y, z) in float
// bounds: 0 <= x < 1, 0 <= y < 1, 0 <= z < 1
// launch: grid-stride loop

__device__ float interpolate(float* field, float x, float y, float z, int sizeX, int sizeY, int sizeZ) {
    int ix = __float2int_rn(x * (sizeX - 1));
    int iy = __float2int_rn(y * (sizeY - 1));
    int iz = __float2int_rn(z * (sizeZ - 1));
    
    float wx = x * (sizeX - 1) - ix;
    float wy = y * (sizeY - 1) - iy;
    float wz = z * (sizeZ - 1) - iz;
    
    float f000 = field[ix * sizeY * sizeZ + iy * sizeZ + iz];
    float f100 = field[(ix + 1) * sizeY * sizeZ + iy * sizeZ + iz]; // OUT-OF-BOUNDS READ
    float f010 = field[ix * sizeY * sizeZ + (iy + 1) * sizeZ + iz];
    float f110 = field[(ix + 1) * sizeY * sizeZ + (iy + 1) * sizeZ + iz];
    
    float f001 = field[ix * sizeY * sizeZ + iy * sizeZ + (iz + 1)];
    float f101 = field[(ix + 1) * sizeY * sizeZ + iy * sizeZ + (iz + 1)];
    float f011 = field[ix * sizeY * sizeZ + (iy + 1) * sizeZ + (iz + 1)];
    float f111 = field[(ix + 1) * sizeY * sizeZ + (iy + 1) * sizeZ + (iz + 1)];
    
    float f0w = f000 * (1.0f - wz) + f001 * wz;
    float f1w = f100 * (1.0f - wz) + f101 * wz; // OUT-OF-BOUNDS READ
    float f2w = f010 * (1.0f - wz) + f011 * wz;
    float f3w = f110 * (1.0f - wz) + f111 * wz;
    
    float fxyw = f0w * (1.0f - wy) + f2w * wy;
    float fxzw = f1w * (1.0f - wy) + f3w * wy; // OUT-OF-BOUNDS READ
    
    return fxyw * (1.0f - wx) + fxzw * wx;
}

extern "C" __global__ void kernel_entry(float* positions, float* forces, float* field, int sizeX, int sizeY, int sizeZ, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float x = positions[idx * 3];
    float y = positions[idx * 3 + 1];
    float z = positions[idx * 3 + 2];

    float force = interpolate(field, x, y, z, sizeX, sizeY, sizeZ);

    forces[idx] = force;
}
