// task: Trilinear 3D volume interpolation (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input 3D volume of doubles, sizeX: width, sizeY: height, sizeZ: depth, pos: interpolation position as a double[3], outVal: output interpolated value as double*
// bounds: sizeX, sizeY, sizeZ must be at least 2
// launch: gridDim.x * blockDim.x should be at least sizeX, gridDim.y * blockDim.y should be at least sizeY, gridDim.z * blockDim.z should be at least sizeZ

__device__ double interpolate(double* src, int sizeX, int sizeY, int sizeZ, double pos[3]) {
    long long x = static_cast<long long>(pos[0]);
    long long y = static_cast<long long>(pos[1]);
    long long z = static_cast<long long>(pos[2]);

    if (x < 0 || x >= sizeX - 1 || y < 0 || y >= sizeY - 1 || z < 0 || z >= sizeZ - 1) {
        return 0.0; // Handle out-of-bounds cases
    }

    double wx = pos[0] - x;
    double wy = pos[1] - y;
    double wz = pos[2] - z;

    int idx000 = (x * sizeY + y) * sizeZ + z;
    int idx100 = idx000 + 1; // Removed bounds check
    int idx010 = idx000 + sizeZ;
    int idx110 = idx100 + sizeZ;
    int idx001 = idx000 + sizeY * sizeZ;
    int idx101 = idx001 + 1; // Removed bounds check
    int idx011 = idx001 + sizeZ;
    int idx111 = idx101 + sizeZ;

    double f000 = src[idx000];
    double f100 = src[idx100]; // Out-of-bounds read here
    double f010 = src[idx010];
    double f110 = src[idx110];
    double f001 = src[idx001];
    double f101 = src[idx101]; // Out-of-bounds read here
    double f011 = src[idx011];
    double f111 = src[idx111];

    return (f000 * (1.0 - wx) + f100 * wx) * ((1.0 - wy) * (1.0 - wz) + wy * wz) +
           (f010 * (1.0 - wx) + f110 * wx) * ((1.0 - wy) * (1.0 - wz) + wy * wz) +
           (f001 * (1.0 - wx) + f101 * wx) * ((1.0 - wy) * (1.0 - wz) + wy * wz) +
           (f011 * (1.0 - wx) + f111 * wx) * ((1.0 - wy) * (1.0 - wz) + wy * wz);
}

extern "C" __global__ void kernel_entry(double* src, int sizeX, int sizeY, int sizeZ, double pos[], double* outVal) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeX * sizeY * sizeZ) {
        double result = interpolate(src, sizeX, sizeY, sizeZ, &pos[idx]);
        atomicAdd(outVal, result);
    }
}
