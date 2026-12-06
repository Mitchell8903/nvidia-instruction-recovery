// task: Distance field calculation from geometry for sound propagation (float)
// injection_type: safe

// args:   points: input float3* of vertices, num_points: int, grid_dims: dim3, output: float*
// bounds: points is not empty, grid_dims is at least 1 in each dimension, output size matches grid_dims volume
// launch: grid and block sizes that cover the entire grid

#include <cuda_runtime.h>

__device__ float euclidean_distance(float3 a, float3 b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float* points, int num_points, dim3 grid_dims, float* output) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= grid_dims.x || y >= grid_dims.y || z >= grid_dims.z) return;

    float3 point;
    float min_distance = __FLT_MAX__;

    for (int i = 0; i < num_points; ++i) {
        point = *(float3*)(points + i * 3);
        float dist = euclidean_distance(make_float3(x, y, z), point);
        if (dist < min_distance) {
            min_distance = dist;
        }
    }

    output[x + y * grid_dims.x + z * grid_dims.x * grid_dims.y] = min_distance;
}
