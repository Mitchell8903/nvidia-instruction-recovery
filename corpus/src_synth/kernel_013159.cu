// task: Extract a 2D slice from a 3D volume along the Y-axis (trilinear) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vol: input 3D volume, out: output 2D slice, idxY: index of the Y-slice, dimX: width of the 3D volume, dimZ: depth of the 3D volume
// bounds: idxY >= 0 && idxY < dimZ && dimX > 0 && dimZ > 0
// launch: gridDim.x = (dimX + blockDim.x - 1) / blockDim.x, gridDim.y = 1, blockDim.x must be power of two and <= 256

__device__ float trilinear_interpolation(float* vol, int idxX, int idxY, int idxZ, int dimX, int dimZ) {
    float x = (idxX + 0.5f) / dimX;
    float y = idxY;
    float z = (idxZ + 0.5f) / dimZ;

    int idx000 = ((int)(x * (dimX - 1))) + ((int)(y * (dimZ - 1))) * dimX;
    int idx100 = idx000 + 1;
    int idx010 = idx000 + dimX;
    int idx110 = idx010 + 1;
    int idx001 = idx000 + (dimZ - 1) * dimX;
    int idx101 = idx001 + 1;
    int idx011 = idx001 + dimX;
    int idx111 = idx011 + 1;

    float xfrac = x * (dimX - 1) - (int)(x * (dimX - 1));
    float yfrac = y;
    float zfrac = z * (dimZ - 1) - (int)(z * (dimZ - 1));

    return (
        (1.0f - xfrac) * ((1.0f - yfrac) * ((1.0f - zfrac) * vol[idx000] + zfrac * vol[idx001]) +
                          yfrac * ((1.0f - zfrac) * vol[idx010] + zfrac * vol[idx011])) +
        xfrac * ((1.0f - yfrac) * ((1.0f - zfrac) * vol[idx100] + zfrac * vol[idx101]) +
                  yfrac * ((1.0f - zfrac) * vol[idx110] + zfrac * vol[idx111]))
    );
}

extern "C" __global__ void kernel_entry(float* vol, float* out, int idxY, int dimX, int dimZ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dimX) {
        out[idx] = trilinear_interpolation(vol, idx, idxY, 0, dimX, dimZ);
        __syncthreads(); // Remove this barrier to introduce the race
        out[idx + dimX] = trilinear_interpolation(vol, idx, idxY, dimZ - 1, dimX, dimZ);
    }
}
