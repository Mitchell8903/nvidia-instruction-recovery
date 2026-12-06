// task: Trilinear 3D volume interpolation using cooperative groups to fetch 4x4x4 data into shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputVol - float pointer to the 3D volume, dimX - int dimension of X, dimY - int dimension of Y, dimZ - int dimension of Z, output - float pointer to store interpolated values, x - float target X coordinate, y - float target Y coordinate, z - float target Z coordinate
// bounds: 0 <= x < dimX, 0 <= y < dimY, 0 <= z < dimZ
// launch: grid stride loop over x, y, z with block size of (16, 16, 16)

__device__ __forceinline__ float interpolate(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(const float* inputVol, int dimX, int dimY, int dimZ, float* output, float x, float y, float z) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= dimX * dimY * dimZ) return;

    int ix = globalIdx % dimX;
    int iy = (globalIdx / dimX) % dimY;
    int iz = globalIdx / (dimX * dimY);

    float dx = x - ix;
    float dy = y - iy;
    float dz = z - iz;

    int bx = threadIdx.x / 4;
    int by = threadIdx.y / 4;
    int bz = threadIdx.z / 4;

    __shared__ float sharedMem[16][16][16];

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 4; ++k) {
                int ix_shared = bx * 4 + i;
                int iy_shared = by * 4 + j;
                int iz_shared = bz * 4 + k;

                int ix_vol = ix + i - 1;
                int iy_vol = iy + j - 1;
                int iz_vol = iz + k - 1;

                if (ix_vol >= 0 && ix_vol < dimX && iy_vol >= 0 && iy_vol < dimY && iz_vol >= 0 && iz_vol < dimZ) {
                    sharedMem[ix_shared][iy_shared][iz_shared] = inputVol[iz_vol * dimX * dimY + iy_vol * dimX + ix_vol];
                } else {
                    sharedMem[ix_shared][iy_shared][iz_shared] = 0.0f;
                }
            }
        }
    }

    // Removed __syncthreads()

    float interpolatedValue = 0.0f;

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 4; ++k) {
                float x_frac = interpolate(dx, sharedMem[bx * 4 + i][by * 4 + j][bz * 4 + k], i);
                interpolatedValue += interpolate(dy, x_frac, j);
            }
        }
    }

    output[globalIdx] = interpolatedValue;
}
