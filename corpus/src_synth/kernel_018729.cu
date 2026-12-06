// task: Extract iso-surface vertices from a 3D binary volume (marching cubes pre-processing)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_volume: pointer to input 3D binary volume, dims: dimensions of the volume
// bounds: dims.x > 0, dims.y > 0, dims.z > 0
// launch: one block per voxel in the volume

extern "C" __global__ void kernel_entry(char* d_volume, int3 dims) {
    // calculate global thread index
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    // bounds check
    if (x >= dims.x || y >= dims.y || z >= dims.z) return;

    // calculate volume indices for the current voxel and its 26 neighbors
    int idx = z * dims.x * dims.y + y * dims.x + x;
    int offsets[27] = {0, 1, 8, 9, 24, 25, 32, 33, -1, -1, 7, 6, 15, 14, 23, 22, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};

    // read the current voxel and its neighbors
    char values[27];
    for (int i = 0; i < 27; ++i) {
        int nx = x + offsets[i] % 3;
        int ny = y + (offsets[i] / 3) % 3;
        int nz = z + offsets[i] / 9;
        if (nx >= dims.x || ny >= dims.y || nz >= dims.z) values[i] = 0; // boundary padding
        else values[i] = d_volume[nz * dims.x * dims.y + ny * dims.x + nx];
    }

    // determine if the current voxel is part of an iso-surface
    bool is_boundary = false;
    for (int i = 0; i < 27; ++i) {
        if (values[i] != values[(i + 13) % 27]) {
            is_boundary = true;
            break;
        }
    }

    // store the result in global memory
    d_volume[idx] = is_boundary ? 1 : 0;

    // introduce barrier divergence
    __syncthreads();
}
