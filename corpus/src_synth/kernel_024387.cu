// task: Cooperative group trilinear interpolation for a 3D sub-volume (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input 4D volume of floats, dimX: size along X, dimY: size along Y, dimZ: size along Z, x: query point X coordinate, y: query point Y coordinate, z: query point Z coordinate, output: output interpolated value
// bounds: 0 <= x < dimX, 0 <= y < dimY, 0 <= z < dimZ
// launch: grid-stride loop, no shared memory, linear global memory access

extern "C" __global__ void kernel_entry(float* data, int dimX, int dimY, int dimZ, float x, float y, float z, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) {
        float fx = fmaxf(fminf(x, dimX - 1.0f), 0.0f);
        float fy = fmaxf(fminf(y, dimY - 1.0f), 0.0f);
        float fz = fmaxf(fminf(z, dimZ - 1.0f), 0.0f);

        int ix = static_cast<int>(fx);
        int iy = static_cast<int>(fy);
        int iz = static_cast<int>(fz);

        float u = fx - ix;
        float v = fy - iy;
        float w = fz - iz;

        float c111 = data[(iz * dimY + iy) * dimX + ix];
        float c112 = data[(iz * dimY + iy) * dimX + (ix + 1)];
        float c121 = data[((iz * dimY + (iy + 1)) % (dimZ * dimY)) * dimX + ix];
        float c122 = data[((iz * dimY + (iy + 1)) % (dimZ * dimY)) * dimX + (ix + 1)];
        float c211 = data[(iz * dimY + iy) * dimX + (ix + (int)(u > 0.5f))];
        float c212 = data[(iz * dimY + iy) * dimX + (ix + (int)(u > 0.5f) + 1)];
        float c221 = data[((iz * dimY + (iy + 1)) % (dimZ * dimY)) * dimX + (ix + (int)(u > 0.5f))];
        float c222 = data[((iz * dimY + (iy + 1)) % (dimZ * dimY)) * dimX + (ix + (int)(u > 0.5f) + 1)];

        float q11 = c111 * (1 - w) + c112 * w;
        float q12 = c121 * (1 - w) + c122 * w;
        float q21 = c211 * (1 - w) + c212 * w;
        float q22 = c221 * (1 - w) + c222 * w;

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        *output = q11 * (1 - v) + q12 * v + q21 * (1 - u) + q22 * u;
    }
}
