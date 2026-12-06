// task: Marching Cubes (MC) with shared memory for local cell data (float3)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data[0]: input volume data (float3), in_size[0]: dimensions of the input volume, out_data[0]: output mesh data (int4)
// bounds: in_data is a 3D array with dimensions x, y, z where x = in_size[0], y = in_size[1], z = in_size[2]
// launch: grid.x = ceil(in_size[0] / blockDim.x), grid.y = ceil(in_size[1] / blockDim.y), block.z = 1

__device__ float3 getVoxel(float* data, int sizeX, int sizeY, int x, int y, int z) {
    return ((float3*)data)[z * sizeY * sizeX + y * sizeX + x];
}

extern "C" __global__ void kernel_entry(float* in_data, int* out_data, const int in_size[3]) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= in_size[0] || y >= in_size[1]) return;

    // Shared memory for a 2x2x2 cube around the current thread
    __shared__ float3 shared_data[8];
    shared_data[threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y] = getVoxel(in_data, in_size[0], in_size[1], x, y, 0);
    __syncthreads();

    // Perform Marching Cubes operations using shared data
    int idx = threadIdx.x + threadIdx.y * blockDim.x;
    if (idx < 8) {
        // Example operation: count non-zero voxels
        out_data[idx] = getVoxel(in_data, in_size[0], in_size[1], x, y, 0).x != 0.0f ? 1 : 0;
    }
}
