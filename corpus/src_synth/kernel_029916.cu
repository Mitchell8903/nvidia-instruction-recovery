// task: Generate 3D Voronoi outlines from a distance map using marching cubes (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distance_map, float isolevel, float3 grid_size, int* outlines, int* outline_counts) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= grid_size.x || y >= grid_size.y || z >= grid_size.z) return;

    int index = x + y * (long long)grid_size.x + z * (long long)grid_size.x * (long long)grid_size.y;
    float v = distance_map[index]; // Injected oob read vulnerability

    if (v > isolevel) return;

    outlines[index] = 1;
}
