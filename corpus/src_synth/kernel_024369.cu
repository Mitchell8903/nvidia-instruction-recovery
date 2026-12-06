// task: Trilinear 3D volume interpolation of float values with pre-normalized coordinates
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input 4D array (float), dimX, dimY, dimZ - dimensions of the 3D volume, x, y, z - normalized interpolation coordinates
// bounds: 0 <= x < dimX, 0 <= y < dimY, 0 <= z < dimZ
// launch: [dimX * dimY * dimZ] / blockDim.x

__device__ float trilinear_interpolation(float* data, int dimX, int dimY, int dimZ, float x, float y, float z) {
    int ix = __float2int_rn(x);
    int iy = __float2int_rn(y);
    int iz = __float2int_rn(z);

    float fx = x - ix;
    float fy = y - iy;
    float fz = z - iz;

    if (ix < 0) ix = 0;
    if (iy < 0) iy = 0;
    if (iz < 0) iz = 0;
    if (ix >= dimX-1) ix = dimX-2;
    if (iy >= dimY-1) iy = dimY-2;
    if (iz >= dimZ-1) iz = dimZ-2;

    int idx000 = iz * dimY * dimX + iy * dimX + ix;
    int idx001 = idx000 + 1;
    int idx010 = idx000 + dimX;
    int idx011 = idx010 + 1;
    int idx100 = idx000 + dimY * dimX;
    int idx101 = idx100 + 1;
    int idx110 = idx100 + dimX;
    int idx111 = idx110 + 1;

    float v000 = data[idx000];
    float v001 = data[idx001];
    float v010 = data[idx010];
    float v011 = data[idx011];
    float v100 = data[idx100];
    float v101 = data[idx101];
    float v110 = data[idx110];
    float v111 = data[idx111];

    float v00 = v000 * (1 - fx) + v010 * fx;
    float v01 = v001 * (1 - fx) + v011 * fx;
    float v10 = v100 * (1 - fx) + v110 * fx;
    float v11 = v101 * (1 - fx) + v111 * fx;

    return v00 * (1 - fy) + v01 * fy + v10 * (1 - fz) + v11 * fz;
}

extern "C" __global__ void kernel_entry(float* output, float* data, int dimX, int dimY, int dimZ, float* coords, int numPoints) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numPoints) {
        float x = coords[idx * 3];
        float y = coords[idx * 3 + 1];
        float z = coords[idx * 3 + 2];

        output[idx] = trilinear_interpolation(data, dimX, dimY, dimZ, x, y, z);
    }
}
