// task: Perform volume rendering using maximum intensity projection (float, MIP)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   volume_data: input 3D volume data as float pointer
// bounds: grid size is [nx, ny, nz], block size is [bx, by, bz]
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

extern "C" __global__ void kernel_entry(float* volume_data, float* output, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    float max_val = -__FLT_MAX__;
    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            const int linear_idx = idx + nx * (idy + ny * iz);
            if (volume_data[linear_idx] > max_val) {
                max_val = volume_data[linear_idx];
            }
        }
    }

    // Removed __syncthreads()
    output[idx + nx * (idy + ny * idz)] = max_val;
}
