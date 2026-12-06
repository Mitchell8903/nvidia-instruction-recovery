// task: Extract an arbitrary plane from a 3D scalar field (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input 3D scalar field, planes: output planes, width: width of the field, height: height of the field, depth: depth of the field, num_planes: number of planes to extract, plane_offset: offset for plane extraction
// bounds: width > 0, height > 0, depth > 0, num_planes > 0, plane_offset >= 0 and < depth
// launch: gridDim.x = (width + 15) / 16, gridDim.y = (height + 15) / 16, blockDim.x = 16, blockDim.y = 16
extern "C" __global__ void kernel_entry(float* data, float* planes, int width, int height, int depth, int num_planes, int plane_offset) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_data[16][16];
    shared_data[threadIdx.y][threadIdx.x] = data[(long long)y * width + x];
    // Removed the __syncthreads() here
    for (int z = plane_offset; z < depth && z - plane_offset < num_planes; ++z) {
        const int global_index = (long long)y * width + x + (long long)(z - plane_offset) * width * height;
        planes[global_index] = shared_data[threadIdx.y][threadIdx.x];
    }
}
