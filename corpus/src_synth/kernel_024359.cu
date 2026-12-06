// task: Trilinear 3D volume interpolation with output to `__managed__` memory (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input float volume data, dimX, dimY, dimZ: dimensions of the volume, out: output interpolated value at point x, y, z
// bounds: 0 <= x < dimX, 0 <= y < dimY, 0 <= z < dimZ
// launch: grid stride loop, full bounds check

__device__ float interpolate(float* in, int dimX, int dimY, int dimZ, float x, float y, float z) {
    int xi = __float2int_rd(x);
    int yi = __float2int_rd(y);
    int zi = __float2int_rd(z);

    float fx = x - xi;
    float fy = y - yi;
    float fz = z - zi;

    float q00 = in[zi * dimY * dimX + yi * dimX + xi];
    float q01 = in[(zi * dimY + yi + 1) * dimX + xi];
    float q10 = in[(zi + 1) * dimY * dimX + yi * dimX + xi];
    float q11 = in[((zi + 1) * dimY + yi + 1) * dimX + xi];

    float q0 = q00 + (q10 - q00) * fx;
    float q1 = q01 + (q11 - q01) * fx;

    return q0 + (q1 - q0) * fy;
}

extern "C" __global__ void kernel_entry(float* in, int dimX, int dimY, int dimZ, float x, float y, float z, float* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the if (idx < 1) guard to allow multiple threads to write to 'out'
    *out = interpolate(in, dimX, dimY, dimZ, x, y, z);
}
