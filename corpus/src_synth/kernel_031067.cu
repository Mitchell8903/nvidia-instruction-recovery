// task: Compute reflection strength attribute for 3D data, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input 3D data, reflects - output reflection strength
// bounds: data is a valid 3D array with dimensions nx, ny, nz
// launch: each thread computes reflection for one voxel in the grid

__device__ float reflectance(const float x, const float y) {
    return 0.5f * (x + y);
}

extern "C" __global__ void kernel_entry(float* data, float* reflects, int nx, int ny, int nz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) {
        return;
    }

    const int idx3d = idz * nx * ny + idy * nx + idx;
    reflects[idx3d] = reflectance(data[idx3d], data[idx3d]); // Removed __syncthreads()
}
