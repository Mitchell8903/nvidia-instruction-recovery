// task: Perform 3D in-place float2 IFFT via slice-row-column decomposition
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array of complex numbers (float2), out: output array of complex numbers (float2), sizeX: width, sizeY: height, sizeZ: depth
// bounds: sizeX, sizeY, sizeZ > 0
// launch: gridDim.x * blockDim.x >= sizeZ, gridDim.y * blockDim.y >= sizeY, gridDim.z * blockDim.z >= sizeX
extern "C" __global__ void kernel_entry(float2* in, float2* out, int sizeX, int sizeY, int sizeZ) {
    int idx = blockIdx.z * blockDim.z + threadIdx.z;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= sizeX || idy >= sizeY) return;

    for (int iz = blockIdx.x; iz < sizeZ; iz += gridDim.x * blockDim.x) {
        float2 result = make_float2(0.0f, 0.0f);
        for (int jz = 0; jz < sizeZ; ++jz) {
            int idxZ = iz + jz;
            float2 val = in[idy * sizeZ * sizeX + idx * sizeZ + idxZ];
            result.x += val.x * cos(2.0f * M_PI * idxZ * iz / (float)sizeZ);
            result.y -= val.y * sin(2.0f * M_PI * idxZ * iz / (float)sizeZ);
        }
        out[idy * sizeZ * sizeX + idx * sizeZ + iz] = make_float2(result.x, -result.y); // Removed __syncthreads()
    }
}
