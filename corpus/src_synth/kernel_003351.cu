// task: Decompress voxel data for rendering (uint, texture fetch)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_out: output buffer, d_in: input buffer, width: image width, height: image height, depth: image depth
// bounds: width > 0, height > 0, depth > 0, d_out and d_in are properly aligned for uint elements
// launch: gridDim.x * blockDim.x * gridDim.y * blockDim.y * gridDim.z * blockDim.z == width * height * depth

__device__ __forceinline__ uint get_voxel(uint* data, int x, int y, int z, int width, int height) {
    if (x < 0 || x >= width || y < 0 || y >= height || z < 0) return 0;
    return data[(z * height + y) * width + x];
}

extern "C" __global__ void kernel_entry(uint* d_out, uint* d_in, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    d_out[z * height * width + y * width + x] = get_voxel(d_in, x + 1, y, z, width, height); // Injected oob_read
}
