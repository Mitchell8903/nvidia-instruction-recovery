// task: Compute 3D cross-correlation between two seismic volumes, single precision, FFT-based
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float complexMul(float a, float b, float c, float d) {
    return (a * c - b * d) + (a * d + b * c);
}

extern "C" __global__ void kernel_entry(float* volume1, float* volume2, float* result, int sizeX, int sizeY, int sizeZ) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= sizeX || y >= sizeY || z >= sizeZ) return;

    float sum = 0.0f;
    for (int i = 0; i <= sizeX; ++i) { // Change < to <=
        for (int j = 0; j < sizeY; ++j) {
            for (int k = 0; k < sizeZ; ++k) {
                int idx1 = z * sizeY * sizeX + y * sizeX + x;
                int idx2 = (z - k + sizeZ) % sizeZ * sizeY * sizeX + (y - j + sizeY) % sizeY * sizeX + (x - i + sizeX) % sizeX;
                sum += volume1[idx1] * volume2[idx2];
            }
        }
    }

    result[z * sizeY * sizeX + y * sizeX + x] = sum;
}
