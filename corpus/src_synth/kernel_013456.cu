// task: Reconstruct 3D volume from 2D projections using iterative methods (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_volume: pointer to input volume data
// bounds: src_volume is a 3D array with dimensions [nz, ny, nx]
// launch: gridDim.x = nz, blockDim.x = 1; gridDim.y = ny / blockDim.y, blockDim.y = blockDim.z = nx

extern "C" __global__ void kernel_entry(float* src_volume) {
    const long long nz = gridDim.x;
    const long long ny = blockDim.y * gridDim.y;
    const long long nx = blockDim.x;

    const long long iz = blockIdx.x;
    const long long iy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long ix = threadIdx.z;

    if (iz >= nz || iy >= ny || ix >= nx) {
        return;
    }

    const long long idx = iz * ny * nx + iy * nx + ix;

    // WAW race injection: remove atomicAdd and use a plain non-atomic write
    src_volume[idx] += 1.0f;  // Original: atomicAdd(src_volume + idx, 1.0f);
}
